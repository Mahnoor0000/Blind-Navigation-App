"""
Stand-in for the phone app: sends webcam frames to the server the same way the app will.

    python test_client.py                        (server on this laptop)
    python test_client.py http://192.168.x.x:8000  (server on another machine)

Round-trip times include network + JPEG encoding, so they're what the phone will see.
"""
import sys
import threading
import time

import cv2
import requests

SERVER = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
# 127.0.0.1, not "localhost": on Windows localhost tries IPv6 first and adds ~2 s per request.
DETECT_EVERY = 0.8    # seconds
CAPTION_EVERY = 5.0


def to_jpeg(frame) -> bytes:
    # The phone will send roughly this size; full-resolution frames just waste bandwidth.
    h, w = frame.shape[:2]
    if w > 640:
        frame = cv2.resize(frame, (640, int(h * 640 / w)))
    return cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()


def post(path: str, jpeg: bytes) -> dict:
    r = requests.post(SERVER + path, files={"image": ("frame.jpg", jpeg, "image/jpeg")}, timeout=20)
    r.raise_for_status()
    return r.json()


caption_busy = False

def caption_worker(jpeg: bytes):
    # Runs in the background like it will on the phone, so detection keeps going.
    global caption_busy
    t0 = time.perf_counter()
    try:
        c = post("/caption", jpeg)
        print(f"CAPTION (round trip {(time.perf_counter() - t0) * 1000:.0f} ms): {c['caption']}")
    except requests.RequestException as e:
        print(f"caption failed: {e}")
    finally:
        caption_busy = False


if __name__ == "__main__":
    print(requests.get(SERVER + "/health", timeout=5).json())
    cam = cv2.VideoCapture(0)
    last_detect = last_caption = 0.0
    try:
        while True:
            ok, frame = cam.read()
            if not ok:
                break
            now = time.time()

            if now - last_caption >= CAPTION_EVERY and not caption_busy:
                caption_busy = True
                last_caption = now
                threading.Thread(target=caption_worker, args=(to_jpeg(frame),), daemon=True).start()

            if now - last_detect >= DETECT_EVERY:
                last_detect = now
                t0 = time.perf_counter()
                try:
                    d = post("/detect", to_jpeg(frame))
                    rt = (time.perf_counter() - t0) * 1000
                    if d["speak"]:
                        print(f"HAZARD (round trip {rt:.0f} ms): {d['speak']}")
                    else:
                        print(f"  detect round trip {rt:.0f} ms, server {d['total_ms']} ms")
                except requests.RequestException as e:
                    print(f"detect failed: {e}")
    except KeyboardInterrupt:
        pass
    finally:
        cam.release()