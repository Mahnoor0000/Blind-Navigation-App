"""
Detection + captioning pipeline used by the server.

detect(frame)        -> objects found by YOLO and the hazard sentence to speak (or None)
caption(frame)       -> BLIP scene caption
ask(frame, question) -> BLIP-VQA answer to the user's spoken question

Warning wording, confidence thresholds and repeat rules live in fusion_engine.py.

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

from fusion_engine import FusionEngine, MIN_CONF

# models/ is in the project root, one level above backend/
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
YOLO_PATH = str(MODELS_DIR / "yolo_26n_clean.pt")   # 21-class YOLO26n (run9)
BLIP_PATH = str(MODELS_DIR / "blip_nav_v3")         # BLIP fine-tuned on VizWiz + Qwen captions
# Off-the-shelf BLIP-VQA. Uses the local copy if download_vqa.py has been run, otherwise the Hub.
_VQA_LOCAL = MODELS_DIR / "blip_vqa_base"
VQA_PATH = str(_VQA_LOCAL) if _VQA_LOCAL.exists() else "Salesforce/blip-vqa-base"
IMGSZ = 640

# Class-agnostic NMS: without it the model often returns a person box and a dog box
# on the same body.
AGNOSTIC_NMS = True

# Dog/animal gave confident false positives on people in testing, so they need more confidence.
# (All other per-class thresholds are in fusion_engine.CLASS_CONF.)
ANIMAL_CONF = {"dog": 0.60, "animal": 0.60}

# The model labels people close to the camera as "dog". A real dog rarely covers this
# much of the frame at chest height, so large dog/animal boxes are treated as person.
CLOSE_ANIMAL_AS_PERSON = 0.12

MIN_AREA_FRAC = 0.01   # boxes smaller than this are far away, not worth announcing

# A caption is checked against the YOLO labels from a detection this recent
# (to drop captions that name a stop sign / car / stairs YOLO did not see).
LABELS_FRESH_S = 3.0

# Decoding settings chosen from the caption sweep on the 31 test photos.
BLIP_KWARGS = dict(num_beams=3, max_length=45, no_repeat_ngram_size=3, repetition_penalty=1.3)


def _direction(x_center: float, width: int) -> str:
    # Frame split into thirds. (Kept in the response for the app/status; speech uses fusion_engine.)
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

        # The phone asks for /detect about every 0.8 s, so: an object must appear in 2 of the
        # last 4 detections (~1 s) before it is spoken. persist=3 of 5 would delay every
        # warning by ~2 s, too slow while walking.
        self.fusion = FusionEngine(history=4, persist=2, max_repeats=2, forget_s=5.0,
                                   hazard_cooldown=4.0, normal_cooldown=8.0, max_phrases=2)
        self._last_labels: set[str] = set()
        self._last_labels_time = 0.0
        print(f"[pipeline] models loaded on {self.device} in {time.perf_counter() - t0:.1f}s")

    def detect(self, frame_bgr: np.ndarray) -> dict:
        t0 = time.perf_counter()
        h, w = frame_bgr.shape[:2]
        with self._yolo_lock:
            # Run YOLO at the lowest per-class threshold (stairs/pothole 0.25);
            # fusion_engine then applies the stricter threshold for each class.
            r = self.yolo(frame_bgr, conf=MIN_CONF, imgsz=IMGSZ,
                          agnostic_nms=AGNOSTIC_NMS, verbose=False)[0]
            yolo_ms = round((time.perf_counter() - t0) * 1000)

            objects = []
            for (x1, y1, x2, y2), c, k in zip(r.boxes.xyxy.tolist(),
                                              r.boxes.conf.tolist(),
                                              r.boxes.cls.tolist()):
                label = r.names[int(k)]
                if c < ANIMAL_CONF.get(label, 0.0):
                    continue
                # Box area as a fraction of the frame; used as a rough "how close" measure.
                area = (x2 - x1) * (y2 - y1) / (w * h)
                if label in ("dog", "animal") and area > CLOSE_ANIMAL_AS_PERSON:
                    label = "person"
                objects.append({
                    "label": label,
                    "conf": round(c, 3),
                    "dir": _direction((x1 + x2) / 2, w),
                    "x_center": round((x1 + x2) / 2 / w, 3),
                    "area": round(area, 4),
                    "box": [round(x1), round(y1), round(x2), round(y2)],
                })

            # Fusion engine: per-class thresholds, stairs-confusion rule, 2-of-4 frame smoothing,
            # closeness words, at most 2 repeats per object, repeat early if it gets closer.
            phrases = self.fusion.process([o for o in objects if o["area"] >= MIN_AREA_FRAC])
            # The phone always speaks /detect warnings (they interrupt captions), so count them as said.
            self.fusion.confirm_spoken()
            self._last_labels = set(self.fusion.last_seen_labels)
            self._last_labels_time = time.time()

        return {
            # ". " between objects makes the phone pause briefly between them
            "speak": ". ".join(phrases) if phrases else None,
            "objects": objects,
            "yolo_ms": yolo_ms,
            "ms": round((time.perf_counter() - t0) * 1000),
        }

    def caption(self, frame_bgr: np.ndarray) -> dict:
        if self.blip is None:
            raise RuntimeError("caption model not loaded (load_caption=False)")
        t0 = time.perf_counter()
        img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))   # BLIP expects RGB
        with self._blip_lock, torch.no_grad():
            inputs = self.proc(images=img, return_tensors="pt").to(self.device)
            out = self.blip.generate(**inputs, **BLIP_KWARGS)
            raw = _clean_caption(self.proc.decode(out[0], skip_special_tokens=True))
            # Drop captions naming a hazard YOLO did not see, cut "leading up/down" off stairs,
            # skip exact repeats. Only checked against a recent detection.
            fresh = time.time() - self._last_labels_time < LABELS_FRESH_S
            text = self.fusion.clean_caption(raw, self._last_labels if fresh else None)
        return {"caption": text, "raw_caption": raw,
                "ms": round((time.perf_counter() - t0) * 1000)}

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
    nav = NavPipeline(load_vqa=False)
    cam = cv2.VideoCapture(0)
    last_caption = 0.0
    last_detect = 0.0
    show_window = True   # headless OpenCV has no imshow, so this gets turned off
    print("[pipeline] running - press q in the video window (or Ctrl+C) to quit")

    try:
        d = {"objects": []}
        while True:
            ok, frame = cam.read()
            if not ok:
                print("[pipeline] camera read failed")
                break

            # Same pace as the phone (one detection every 0.8 s), so the 2-of-4 smoothing
            # and the cooldowns behave like they will on the phone.
            if time.time() - last_detect >= 0.8:
                last_detect = time.time()
                d = nav.detect(frame)
                if d["speak"]:
                    print(f"SPEAK  ({d['ms']} ms): {d['speak']}")
                else:
                    seen = ", ".join(f"{o['label']} {o['conf']:.2f} (area {o['area']:.2f})"
                                     for o in d["objects"])
                    print(f"  detect {d['ms']} ms: {seen or '-'}")

            if time.time() - last_caption > 6:
                c = nav.caption(frame)
                shown = c["caption"] or f"(dropped) {c['raw_caption']}"
                print(f"CAPTION ({c['ms']} ms): {shown}")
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