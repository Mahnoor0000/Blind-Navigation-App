"""
pipeline.py - the whole FYP pipeline behind two functions, no camera/UI code.

    from pipeline import NavPipeline
    nav = NavPipeline()
    nav.detect(frame_bgr)   -> {"speak": "stairs ahead" | None, "objects": [...], "ms": 210}
    nav.caption(frame_bgr)  -> {"caption": "a hallway with a door ahead", "ms": 4100}

Run directly to test with the laptop webcam:
    python pipeline.py            (press q to quit)

Put this file in FYP1/ (next to models/).
"""
import re
import threading
import time

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import BlipForConditionalGeneration, BlipProcessor
from ultralytics import YOLO

# ---------------- config ----------------
YOLO_PATH = "models/yolo_26n_clean.pt"   # clean 21-class YOLO26n (run9)
BLIP_PATH = "models/blip_nav_v3"         # BLIP + VizWiz + Qwen
CONF = 0.40
IMGSZ = 640

COOLDOWN_S = 4.0       # don't repeat the same (label, direction) within this many seconds
MAX_ANNOUNCE = 2       # at most this many hazards in one sentence
MIN_AREA_FRAC = 0.01   # ignore tiny (far away) boxes: < 1% of the frame

# Higher = more urgent. Classes not listed here are never spoken
# (shelf, fire_extinguisher, etc. are detected but stay silent).
PRIORITY = {
    "stairs": 10, "pothole": 10, "vehicle": 9, "obstacle": 8, "traffic_cone": 8,
    "pole": 7, "person": 6, "animal": 6, "dog": 6, "bench": 5, "chair": 5,
    "table": 5, "bin": 5, "door": 4, "crosswalk": 4, "traffic_light": 4,
    "stop_sign": 3, "elevator": 3, "fire_hydrant": 3,
}

BLIP_KWARGS = dict(num_beams=3, max_length=45, no_repeat_ngram_size=3, repetition_penalty=1.3)


def _direction(x_center: float, width: int) -> str:
    f = x_center / width
    if f < 0.33:
        return "on your left"
    if f > 0.66:
        return "on your right"
    return "ahead"


def _clean_caption(text: str) -> str:
    text = text.strip()
    text = re.sub(r"\b(\w+)( \1\b)+", r"\1", text)   # "a a door" -> "a door"
    return text[:1].upper() + text[1:] if text else text


class NavPipeline:
    def __init__(self, yolo_path=YOLO_PATH, blip_path=BLIP_PATH, load_caption=True):
        t0 = time.perf_counter()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.yolo = YOLO(yolo_path)
        self.yolo(np.zeros((IMGSZ, IMGSZ, 3), np.uint8), imgsz=IMGSZ, verbose=False)  # warm-up

        self.blip = self.proc = None
        if load_caption:
            self.proc = BlipProcessor.from_pretrained(blip_path)
            self.blip = BlipForConditionalGeneration.from_pretrained(blip_path).to(self.device).eval()

        # separate locks: a slow caption must never block hazard detection
        self._yolo_lock = threading.Lock()
        self._blip_lock = threading.Lock()
        self._last_spoken: dict[tuple[str, str], float] = {}
        print(f"[pipeline] models loaded on {self.device} in {time.perf_counter() - t0:.1f}s")

    # ---------- fast path ----------
    def detect(self, frame_bgr: np.ndarray) -> dict:
        t0 = time.perf_counter()
        h, w = frame_bgr.shape[:2]
        with self._yolo_lock:
            r = self.yolo(frame_bgr, conf=CONF, imgsz=IMGSZ, verbose=False)[0]

        objects = []
        for (x1, y1, x2, y2), c, k in zip(r.boxes.xyxy.tolist(),
                                          r.boxes.conf.tolist(),
                                          r.boxes.cls.tolist()):
            objects.append({
                "label": r.names[int(k)],
                "conf": round(c, 3),
                "dir": _direction((x1 + x2) / 2, w),
                "area": round((x2 - x1) * (y2 - y1) / (w * h), 4),
                "box": [round(x1), round(y1), round(x2), round(y2)],
            })

        return {
            "speak": self._hazard_sentence(objects),
            "objects": objects,
            "ms": round((time.perf_counter() - t0) * 1000),
        }

    def _hazard_sentence(self, objects: list) -> str | None:
        now = time.time()
        candidates = sorted(
            (o for o in objects if o["label"] in PRIORITY and o["area"] >= MIN_AREA_FRAC),
            key=lambda o: (PRIORITY[o["label"]], o["area"]),   # most urgent, then closest
            reverse=True,
        )
        phrases, seen = [], set()
        for o in candidates:
            key = (o["label"], o["dir"])
            if key in seen or now - self._last_spoken.get(key, 0) < COOLDOWN_S:
                continue
            seen.add(key)
            self._last_spoken[key] = now
            phrases.append(f"{o['label'].replace('_', ' ')} {o['dir']}")
            if len(phrases) >= MAX_ANNOUNCE:
                break
        return ", ".join(phrases) if phrases else None

    # ---------- slow path ----------
    def caption(self, frame_bgr: np.ndarray) -> dict:
        if self.blip is None:
            raise RuntimeError("caption model not loaded (load_caption=False)")
        t0 = time.perf_counter()
        img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        with self._blip_lock, torch.no_grad():
            inputs = self.proc(images=img, return_tensors="pt").to(self.device)
            out = self.blip.generate(**inputs, **BLIP_KWARGS)
            text = self.proc.decode(out[0], skip_special_tokens=True)
        return {"caption": _clean_caption(text), "ms": round((time.perf_counter() - t0) * 1000)}


# ---------------- webcam test ----------------
if __name__ == "__main__":
    nav = NavPipeline()
    cam = cv2.VideoCapture(0)
    last_caption = 0.0
    show_window = True   # switched off automatically if OpenCV has no GUI support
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
                print(f"  detect {d['ms']} ms, {len(d['objects'])} objects")

            if time.time() - last_caption > 5:
                c = nav.caption(frame)   # blocks here; in the server it runs separately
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