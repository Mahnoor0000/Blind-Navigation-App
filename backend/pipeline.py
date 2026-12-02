"""
Detection + captioning pipeline used by the server.

detect(frame)        -> objects found by YOLO and the hazard sentence to speak (or None)
caption(frame)       -> BLIP scene caption
ask(frame, question) -> BLIP-VQA answer to the user's spoken question

Run this file directly to test it on the laptop webcam.
"""
import re
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import BlipForConditionalGeneration, BlipForQuestionAnswering, BlipProcessor
from ultralytics import YOLO

# models/ is in the project root, one level above backend/
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
YOLO_PATH = str(MODELS_DIR / "yolo_26n_clean.pt")   # 21-class YOLO26n (run9)
BLIP_PATH = str(MODELS_DIR / "blip_nav_v3")         # BLIP fine-tuned on VizWiz + Qwen captions
# Off-the-shelf BLIP-VQA. Uses the local copy if download_vqa.py has been run, otherwise the Hub.
_VQA_LOCAL = MODELS_DIR / "blip_vqa_base"
VQA_PATH = str(_VQA_LOCAL) if _VQA_LOCAL.exists() else "Salesforce/blip-vqa-base"
CONF = 0.40
IMGSZ = 640

# Class-agnostic NMS: without it the model often returns a person box and a dog box
# on the same body.
AGNOSTIC_NMS = True

# Dog/animal gave confident false positives on people in testing, so they need more confidence.
CLASS_CONF = {"dog": 0.60, "animal": 0.60}

# The model labels people close to the camera as "dog". A real dog rarely covers this
# much of the frame at chest height, so large dog/animal boxes are treated as person.
CLOSE_ANIMAL_AS_PERSON = 0.12

COOLDOWN_S = 4.0       # gap between the two warnings for the same object
MAX_REPEATS = 2        # each object is announced at most this many times, then left to the captions
FORGET_S = 5.0         # an object unseen this long counts as gone; if it comes back it is warned about again
MAX_ANNOUNCE = 2       # keep warnings short: at most two objects per sentence
MIN_AREA_FRAC = 0.01   # boxes smaller than this are far away, not worth announcing

# Speaking priority. Classes missing from this table are detected but never spoken.
PRIORITY = {
    "stairs": 10, "pothole": 10, "vehicle": 9, "obstacle": 8, "traffic_cone": 8,
    "pole": 7, "person": 6, "animal": 6, "dog": 6, "bench": 5, "chair": 5,
    "table": 5, "bin": 5, "door": 4, "crosswalk": 4, "traffic_light": 4,
    "stop_sign": 3, "elevator": 3, "fire_hydrant": 3,
}

# Decoding settings chosen from the caption sweep on the 31 test photos.
BLIP_KWARGS = dict(num_beams=3, max_length=45, no_repeat_ngram_size=3, repetition_penalty=1.3)


def _direction(x_center: float, width: int) -> str:
    # Frame split into thirds.
    f = x_center / width
    if f < 0.33:
        return "on your left"
    if f > 0.66:
        return "on your right"
    return "ahead"


def _clean_caption(text: str) -> str:
    text = text.strip()
    text = re.sub(r"\b(\w+)( \1\b)+", r"\1", text)   # BLIP sometimes repeats a word
    return text[:1].upper() + text[1:] if text else text


class NavPipeline:
    def __init__(self, yolo_path=YOLO_PATH, blip_path=BLIP_PATH, vqa_path=VQA_PATH,
                 load_caption=True, load_vqa=True):
        t0 = time.perf_counter()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.yolo = YOLO(yolo_path)
        # First inference is slow, so run one on a blank image at startup.
        self.yolo(np.zeros((IMGSZ, IMGSZ, 3), np.uint8), imgsz=IMGSZ, verbose=False)

        self.blip = self.proc = None
        if load_caption:
            self.proc = BlipProcessor.from_pretrained(blip_path)
            self.blip = BlipForConditionalGeneration.from_pretrained(blip_path).to(self.device).eval()

        self.vqa = self.vqa_proc = None
        if load_vqa:
            self.vqa_proc = BlipProcessor.from_pretrained(vqa_path)
            self.vqa = BlipForQuestionAnswering.from_pretrained(vqa_path).to(self.device).eval()

        # Separate locks so a 4-5 s caption doesn't hold up detection requests.
        self._yolo_lock = threading.Lock()
        self._blip_lock = threading.Lock()
        self._vqa_lock = threading.Lock()
        # (label, direction) -> {"count", "last_spoken", "last_seen"}
        self._announced: dict[tuple[str, str], dict] = {}
        print(f"[pipeline] models loaded on {self.device} in {time.perf_counter() - t0:.1f}s")

    def detect(self, frame_bgr: np.ndarray) -> dict:
        t0 = time.perf_counter()
        h, w = frame_bgr.shape[:2]
        with self._yolo_lock:
            r = self.yolo(frame_bgr, conf=CONF, imgsz=IMGSZ,
                          agnostic_nms=AGNOSTIC_NMS, verbose=False)[0]

        objects = []
        for (x1, y1, x2, y2), c, k in zip(r.boxes.xyxy.tolist(),
                                          r.boxes.conf.tolist(),
                                          r.boxes.cls.tolist()):
            label = r.names[int(k)]
            if c < CLASS_CONF.get(label, CONF):
                continue
            # Box area as a fraction of the frame; used as a rough "how close" measure.
            area = (x2 - x1) * (y2 - y1) / (w * h)
            if label in ("dog", "animal") and area > CLOSE_ANIMAL_AS_PERSON:
                label = "person"
            objects.append({
                "label": label,
                "conf": round(c, 3),
                "dir": _direction((x1 + x2) / 2, w),
                "area": round(area, 4),
                "box": [round(x1), round(y1), round(x2), round(y2)],
            })

        return {
            "speak": self._hazard_sentence(objects),
            "objects": objects,
            "ms": round((time.perf_counter() - t0) * 1000),
        }

    def _hazard_sentence(self, objects: list) -> str | None:
        now = time.time()

        # Detections flicker frame to frame, so only forget an object after FORGET_S without it.
        self._announced = {k: v for k, v in self._announced.items()
                           if now - v["last_seen"] < FORGET_S}
        for o in objects:
            entry = self._announced.get((o["label"], o["dir"]))
            if entry:
                entry["last_seen"] = now

        # Most urgent class first; for the same class, the bigger (closer) box first.
        candidates = sorted(
            (o for o in objects if o["label"] in PRIORITY and o["area"] >= MIN_AREA_FRAC),
            key=lambda o: (PRIORITY[o["label"]], o["area"]),
            reverse=True,
        )
        phrases, seen = [], set()
        for o in candidates:
            key = (o["label"], o["dir"])
            entry = self._announced.get(key)
            if key in seen or (entry and (entry["count"] >= MAX_REPEATS
                                          or now - entry["last_spoken"] < COOLDOWN_S)):
                continue
            seen.add(key)
            if entry is None:
                entry = self._announced[key] = {"count": 0, "last_spoken": 0.0, "last_seen": now}
            entry["count"] += 1
            entry["last_spoken"] = now
            phrases.append(f"{o['label'].replace('_', ' ')} {o['dir']}")
            if len(phrases) >= MAX_ANNOUNCE:
                break
        return ", ".join(phrases) if phrases else None

    def caption(self, frame_bgr: np.ndarray) -> dict:
        if self.blip is None:
            raise RuntimeError("caption model not loaded (load_caption=False)")
        t0 = time.perf_counter()
        img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))   # BLIP expects RGB
        with self._blip_lock, torch.no_grad():
            inputs = self.proc(images=img, return_tensors="pt").to(self.device)
            out = self.blip.generate(**inputs, **BLIP_KWARGS)
            text = self.proc.decode(out[0], skip_special_tokens=True)
        return {"caption": _clean_caption(text), "ms": round((time.perf_counter() - t0) * 1000)}


    def ask(self, frame_bgr: np.ndarray, question: str) -> dict:
        if self.vqa is None:
            raise RuntimeError("VQA model not loaded (load_vqa=False)")
        t0 = time.perf_counter()
        img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        with self._vqa_lock, torch.no_grad():
            inputs = self.vqa_proc(images=img, text=question, return_tensors="pt").to(self.device)
            out = self.vqa.generate(**inputs, max_length=20)
            answer = self.vqa_proc.decode(out[0], skip_special_tokens=True).strip()
        return {"question": question, "answer": _clean_caption(answer),
                "ms": round((time.perf_counter() - t0) * 1000)}


# Webcam test. Captioning blocks the loop here; the server runs it separately.
if __name__ == "__main__":
    nav = NavPipeline()
    cam = cv2.VideoCapture(0)
    last_caption = 0.0
    show_window = True   # headless OpenCV has no imshow, so this gets turned off
    print("[pipeline] running - press q in the video window (or Ctrl+C) to quit")

    try:
        while True:
            ok, frame = cam.read()
            if not ok:
                print("[pipeline] camera read failed")
                break

            d = nav.detect(frame)
            if d["speak"]:
                print(f"HAZARD ({d['ms']} ms): {d['speak']}")
            else:
                seen = ", ".join(f"{o['label']} {o['conf']:.2f} (area {o['area']:.2f})"
                                 for o in d["objects"])
                print(f"  detect {d['ms']} ms: {seen or '-'}")

            if time.time() - last_caption > 5:
                c = nav.caption(frame)
                print(f"CAPTION ({c['ms']} ms): {c['caption']}")
                last_caption = time.time()

            if show_window:
                for o in d["objects"]:
                    x1, y1, x2, y2 = o["box"]
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, f"{o['label']} {o['conf']:.2f}", (x1, y1 - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                try:
                    cv2.imshow("pipeline test", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                except cv2.error:
                    show_window = False
                    print("[pipeline] no OpenCV window support - printing only (Ctrl+C to stop)")
    except KeyboardInterrupt:
        pass
    finally:
        cam.release()
        if show_window:
            cv2.destroyAllWindows()