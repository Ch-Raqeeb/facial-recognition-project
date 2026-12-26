"""
Part D: FastAPI Backend Server.

Run from the project root folder:
    uvicorn server.app:app --reload

Features provided:
  - Model loaded ONCE at server startup (using lifespan hook)
  - Image recognition endpoint:        POST /detect/image
  - Video processing endpoint:         POST /detect/video  (configurable frame skipping)
  - Live webcam streaming WebSocket:   WS   /ws/live       (configurable frame skipping + FPS/latency)
  - Enrolment & gallery endpoints:     POST /enroll, GET /people, DELETE /people/{name}
  - Live settings control:             GET /config, PATCH /config
  - Serves the HTML/JS/CSS frontend at http://127.0.0.1:8000
"""

import json
import os
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from server.config import MAX_VIDEO_FRAMES, OUTPUTS_DIR, RUNTIME_CONFIG, WEB_DIR
from server.recognizer import FaceRecognizerService

# Shared service instance created once at startup
service: Optional[FaceRecognizerService] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global service
    service = FaceRecognizerService()
    if service.model is not None:
        RUNTIME_CONFIG["threshold"] = service.default_threshold
    yield


app = FastAPI(title="VisionID Facial Recognition API", lifespan=lifespan)


def decode_image_bytes(raw_bytes):
    """Turn uploaded JPEG/PNG bytes into an OpenCV BGR image array."""
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Could not read this file as a valid image.")
    return img


def ensure_model_ready():
    if service is None or service.model is None:
        raise HTTPException(
            status_code=503,
            detail="No trained model found in saved_models/. Run pipeline/04_train_model.py first.",
        )


# ------------------------------------------------------------------
# Status & Live Settings
# ------------------------------------------------------------------
class ConfigUpdate(BaseModel):
    threshold: Optional[float] = None
    frame_skip: Optional[int] = None
    match_method: Optional[str] = None


@app.get("/health")
def health():
    return {
        "status": "ok",
        "device": str(service.device) if service else "cpu",
        "model_loaded": bool(service and service.model is not None),
        "detector": service.detector.method if service else "none",
        "model_meta": service.model_meta if service else {},
        "gallery_count": len(service.gallery.records) if service else 0,
    }


@app.get("/config")
def get_config():
    return RUNTIME_CONFIG


@app.patch("/config")
def update_config(payload: ConfigUpdate):
    if payload.threshold is not None:
        RUNTIME_CONFIG["threshold"] = round(max(0.10, min(1.80, payload.threshold)), 2)
    if payload.frame_skip is not None:
        RUNTIME_CONFIG["frame_skip"] = max(1, min(8, int(payload.frame_skip)))
    if payload.match_method in ("centroid", "1nn"):
        RUNTIME_CONFIG["match_method"] = payload.match_method
    return RUNTIME_CONFIG


@app.get("/eval-summary")
def eval_summary():
    """Return any saved evaluation JSON reports so the UI can display model metrics."""
    reports = {}
    if OUTPUTS_DIR.exists():
        for path in sorted(OUTPUTS_DIR.glob("eval_report_*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            reports[data.get("mining", path.stem)] = data
    return reports


# ------------------------------------------------------------------
# Enrolment & Gallery Management
# ------------------------------------------------------------------
@app.get("/people")
def list_people():
    return service.gallery.list_public()


@app.delete("/people/{person_name}")
def delete_person(person_name: str):
    if not service.gallery.remove(person_name):
        raise HTTPException(status_code=404, detail=f"'{person_name}' was not found in the gallery.")
    return {"deleted": person_name, "gallery_count": len(service.gallery.records)}


@app.post("/enroll")
async def enroll_person(name: str = Form(...), files: list[UploadFile] = File(...)):
    ensure_model_ready()
    clean_name = name.strip()
    if not clean_name:
        raise HTTPException(status_code=400, detail="Please enter a person's name before enrolling.")
    if not files:
        raise HTTPException(status_code=400, detail="Please upload or capture at least one photo.")

    decoded_imgs = []
    for upload in files:
        content = await upload.read()
        if content:
            decoded_imgs.append(decode_image_bytes(content))

    used_count, record = service.enroll_images(clean_name, decoded_imgs)
    if used_count == 0:
        raise HTTPException(
            status_code=422,
            detail="No face was detected in the provided photos. Face the camera in bright light and try again.",
        )

    return {
        "name": clean_name,
        "photos_received": len(decoded_imgs),
        "faces_enrolled": used_count,
        "total_photos_for_person": record["count"],
        "gallery_count": len(service.gallery.records),
    }


# ------------------------------------------------------------------
# Mode 1: Single Image Recognition
# ------------------------------------------------------------------
@app.post("/detect/image")
async def detect_image(file: UploadFile = File(...)):
    ensure_model_ready()
    img = decode_image_bytes(await file.read())
    t0 = time.perf_counter()
    faces = service.recognize_frame(
        img,
        threshold=RUNTIME_CONFIG["threshold"],
        match_method=RUNTIME_CONFIG["match_method"],
    )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    return {
        "width": img.shape[1],
        "height": img.shape[0],
        "faces": faces,
        "latency_ms": latency_ms,
        "threshold_used": RUNTIME_CONFIG["threshold"],
        "match_method": RUNTIME_CONFIG["match_method"],
    }


# ------------------------------------------------------------------
# Mode 2: Video File Recognition (with configurable frame skipping)
# ------------------------------------------------------------------
@app.post("/detect/video")
async def detect_video(file: UploadFile = File(...), frame_skip: Optional[int] = None):
    ensure_model_ready()
    skip = max(1, min(8, frame_skip or RUNTIME_CONFIG["frame_skip"]))
    suffix = Path(file.filename or "clip.mp4").suffix or ".mp4"

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        temp_path = tmp.name

    cap = cv2.VideoCapture(temp_path)
    if not cap.isOpened():
        os.unlink(temp_path)
        raise HTTPException(status_code=400, detail="Could not open this video file. Try an MP4 or WebM video.")

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    # Browser-recorded WebM files sometimes report 0 or 1000 FPS in OpenCV
    if not (1.0 <= video_fps <= 120.0):
        video_fps = 25.0
    timeline = []
    last_faces = []
    frame_index = 0
    model_runs = 0
    start_time = time.perf_counter()

    try:
        while frame_index < MAX_VIDEO_FRAMES:
            ok, frame = cap.read()
            if not ok:
                break

            # Run the model only every `skip` frames; reuse predictions in between
            if frame_index % skip == 0:
                last_faces = service.recognize_frame(
                    frame,
                    threshold=RUNTIME_CONFIG["threshold"],
                    match_method=RUNTIME_CONFIG["match_method"],
                )
                model_runs += 1

            timeline.append({"frame": frame_index, "faces": last_faces})
            frame_index += 1
    finally:
        cap.release()
        if os.path.exists(temp_path):
            os.unlink(temp_path)

    if frame_index == 0:
        raise HTTPException(status_code=400, detail="This video contains no readable frames.")

    total_time = max(time.perf_counter() - start_time, 1e-6)
    return {
        "video_fps": round(video_fps, 2),
        "total_frames": frame_index,
        "frame_skip": skip,
        "model_runs": model_runs,
        "processing_fps": round(frame_index / total_time, 1),
        "avg_latency_ms": round((total_time / max(1, model_runs)) * 1000.0, 1),
        "results": timeline,
    }


# ------------------------------------------------------------------
# Mode 3: Real-Time Webcam Stream over WebSocket
# ------------------------------------------------------------------
@app.websocket("/ws/live")
async def live_webcam(ws: WebSocket):
    await ws.accept()
    if service is None or service.model is None:
        await ws.send_json({"error": "No trained model loaded on the server."})
        await ws.close()
        return

    frame_counter = 0
    cached_faces = []
    smooth_fps = 0.0
    prev_tick = time.perf_counter()

    try:
        while True:
            raw_bytes = await ws.receive_bytes()
            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                continue

            skip = max(1, min(8, RUNTIME_CONFIG["frame_skip"]))
            ran_model = (frame_counter % skip == 0)
            latency_ms = None

            if ran_model:
                t0 = time.perf_counter()
                cached_faces = service.recognize_frame(
                    frame,
                    threshold=RUNTIME_CONFIG["threshold"],
                    match_method=RUNTIME_CONFIG["match_method"],
                )
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            frame_counter += 1
            now = time.perf_counter()
            inst_fps = 1.0 / max(now - prev_tick, 1e-6)
            smooth_fps = inst_fps if smooth_fps == 0.0 else (0.85 * smooth_fps + 0.15 * inst_fps)
            prev_tick = now

            await ws.send_json({
                "faces": cached_faces,
                "ran_model": ran_model,
                "frame_skip": skip,
                "latency_ms": latency_ms,
                "fps": round(smooth_fps, 1),
            })
    except WebSocketDisconnect:
        pass


# Serve the HTML/JS/CSS frontend last so API routes take priority
if WEB_DIR.exists():
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")
