
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
import io
import base64
from pathlib import Path
from threading import Lock

import cv2
import numpy as np

from PIL import Image, ImageOps
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import torch
from ultralytics import YOLO

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
cv2.setNumThreads(1)
from starlette.concurrency import run_in_threadpool


# Application configuration
app = FastAPI(
    title="AidandeTECT AI API",
    description="YOLO-powered face detection service",
    version="1.0.0"
)

# Allow browser-based Flutter requests.
# Restrict this to your deployed domain before public use.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# Model configuration
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "best.pt"

if not MODEL_PATH.exists():
    raise RuntimeError(f"Model not found: {MODEL_PATH}")

model = YOLO(str(MODEL_PATH))
model_lock = Lock()

MAX_FILE_SIZE = 10 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 20_000_000


@app.get("/")
def home():
    return {
        "application": "AidandeTECT AI",
        "version": "1.0.0",
        "status": "online",
        "model_loaded": True,
        "prediction_endpoint": "/predict",
        "documentation": "/docs"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": True
    }


@app.get("/model-info")
def model_info():
    return {
        "model": "Ultralytics YOLO",
        "classes": model.names,
        "status": "ready"
    }


def process_image(contents, confidence):

    try:
        image = Image.open(io.BytesIO(contents))

        if image.width * image.height > 20_000_000:
            raise ValueError("Image dimensions too large")

        image = ImageOps.exif_transpose(image).convert("RGB")
        image.thumbnail((640, 640))
        image_array = np.array(image)

    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Invalid or unsupported image"
        )

    image_bgr = cv2.cvtColor(
        image_array,
        cv2.COLOR_RGB2BGR
    )

    with model_lock:
        prediction = model.predict(
            source=image_bgr,
            conf=confidence,
            imgsz=320,
            device="cpu",
            verbose=False
        )[0]

    detections = []

    if prediction.boxes is not None:
        for box in prediction.boxes:

            class_id = int(box.cls[0].item())
            score = float(box.conf[0].item())

            coordinates = (
                box.xyxy[0].cpu().tolist()
            )

            label = model.names[class_id]

            detections.append({
                "label": label,
                "confidence": round(score, 4),
                "bounding_box": {
                    "x1": round(coordinates[0], 2),
                    "y1": round(coordinates[1], 2),
                    "x2": round(coordinates[2], 2),
                    "y2": round(coordinates[3], 2)
                }
            })

    annotated_image = prediction.plot()

    success, buffer = cv2.imencode(
        ".jpg",
        annotated_image
    )

    if not success:
        raise HTTPException(
            status_code=500,
            detail="Unable to encode detection image"
        )

    encoded_image = base64.b64encode(
        buffer.tobytes()
    ).decode("utf-8")

    return {
        "success": True,
        "total_faces": len(detections),
        "detections": detections,
        "annotated_image": encoded_image
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    confidence: float = Form(0.50)
):

    if not 0.10 <= confidence <= 0.90:
        raise HTTPException(
            status_code=400,
            detail="Confidence must be between 0.10 and 0.90"
        )

    try:
        contents = await file.read(MAX_FILE_SIZE + 1)
    finally:
        await file.close()

    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Image must not exceed 10 MB"
        )

    return await run_in_threadpool(
        process_image,
        contents,
        confidence
    )
