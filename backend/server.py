"""
API the phone app talks to.

    uvicorn server:app --host 0.0.0.0 --port 8000

GET  /health   check the phone can reach the laptop
POST /detect   JPEG frame -> objects + hazard sentence (fast, call every ~0.8 s)
POST /caption  JPEG frame -> scene caption (slow, call every ~5 s)
POST /ask      JPEG frame + spoken question -> short answer (BLIP-VQA)
"""
import time

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from pipeline import NavPipeline

app = FastAPI(title="Blind Navigation Server")
nav = NavPipeline()   # models load once when the server starts


def read_frame(upload: UploadFile) -> np.ndarray:
    data = upload.file.read()
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="could not decode image")
    return frame


# Plain `def` (not async) on purpose: FastAPI runs these in a thread pool,
# so a slow /caption request doesn't block /detect.

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/detect")
def detect(image: UploadFile = File(...)):
    t0 = time.perf_counter()
    result = nav.detect(read_frame(image))
    result["total_ms"] = round((time.perf_counter() - t0) * 1000)   # includes JPEG decoding
    print(f"/detect  {result['total_ms']:>5} ms  {result['speak'] or ''}")
    return result


@app.post("/caption")
def caption(image: UploadFile = File(...)):
    t0 = time.perf_counter()
    result = nav.caption(read_frame(image))
    result["total_ms"] = round((time.perf_counter() - t0) * 1000)
    print(f"/caption {result['total_ms']:>5} ms  {result['caption']}")
    return result


@app.post("/ask")
def ask(image: UploadFile = File(...), question: str = Form(...)):
    t0 = time.perf_counter()
    result = nav.ask(read_frame(image), question)
    result["total_ms"] = round((time.perf_counter() - t0) * 1000)
    print(f"/ask     {result['total_ms']:>5} ms  Q: {question}  A: {result['answer']}")
    return result