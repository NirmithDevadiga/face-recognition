"""
FastAPI backend for Real-Time Face Emotion Recognition.

Serves a pre-trained PyTorch CNN model for emotion prediction from webcam frames.
Uses OpenCV Haar Cascades for face detection.
"""

import base64
import os
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from model import EmotionCNN

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Relative path to the model weights (portable)
MODEL_PATH = Path(__file__).parent / "models" / "best_fer2013_weights.pkl"

# OpenCV Haar Cascade for face detection
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

# FER-2013 input dimensions
IMG_SIZE = 48

# Global references set during startup
model: EmotionCNN | None = None
face_cascade: cv2.CascadeClassifier | None = None


# ---------------------------------------------------------------------------
# Lifespan — load model once at startup
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the CNN model and Haar Cascade on startup."""
    global model, face_cascade

    # --- Load face detector ---
    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
    if face_cascade.empty():
        raise RuntimeError(f"Failed to load Haar Cascade from {CASCADE_PATH}")
    print(f"[OK] Haar Cascade loaded from {CASCADE_PATH}")

    # --- Load PyTorch model ---
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model weights not found at {MODEL_PATH}. "
            "Please place best_fer2013_weights.pkl in the models/ directory."
        )

    model = EmotionCNN(num_classes=7)
    state_dict = torch.load(str(MODEL_PATH), map_location="cpu", weights_only=False)
    model.load_state_dict(state_dict)
    model.eval()
    print(f"[OK] EmotionCNN loaded from {MODEL_PATH} ({sum(p.numel() for p in model.parameters()):,} parameters)")

    yield  # Application is running

    # Cleanup (nothing heavy to release)
    print("Shutting down — model released.")


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Face Emotion Recognition API",
    description="Real-time face emotion recognition using a PyTorch CNN trained on FER-2013.",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — allow the frontend (served from the same origin or file://) to call the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

class PredictRequest(BaseModel):
    """Base64-encoded JPEG frame from the webcam."""
    image: str  # base64 string (without data URI prefix)


class PredictResponse(BaseModel):
    """Prediction result."""
    emotion: str | None = None
    confidence: float = 0.0
    all_scores: dict[str, float] | None = None
    face_box: list[int] | None = None
    message: str | None = None


# ---------------------------------------------------------------------------
# Prediction endpoint
# ---------------------------------------------------------------------------

@app.post("/predict", response_model=PredictResponse)
async def predict(req: PredictRequest):
    """
    Accept a base64-encoded image, detect a face, and predict the emotion.

    Returns the predicted emotion, confidence, per-class scores, and face bounding box.
    If no face is detected, returns a friendly message instead of crashing.
    """
    # --- Decode the base64 image ---
    try:
        img_bytes = base64.b64decode(req.image)
        img_array = np.frombuffer(img_bytes, dtype=np.uint8)
        frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Could not decode image")
    except Exception as e:
        return PredictResponse(message=f"Invalid image data: {e}")

    # --- Convert to grayscale for face detection ---
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # --- Detect faces ---
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30),
        flags=cv2.CASCADE_SCALE_IMAGE,
    )

    if len(faces) == 0:
        return PredictResponse(message="No face detected")

    # --- Use the largest face ---
    faces_sorted = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
    x, y, w, h = faces_sorted[0]

    # --- Crop and preprocess ---
    face_roi = gray[y : y + h, x : x + w]
    face_resized = cv2.resize(face_roi, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)

    # Normalize to [0, 1] then standardize to [-1, 1]
    face_normalized = face_resized.astype(np.float32) / 255.0
    face_normalized = (face_normalized - 0.5) / 0.5

    # Convert to PyTorch tensor: (1, 1, 48, 48)
    tensor = torch.from_numpy(face_normalized).unsqueeze(0).unsqueeze(0)

    # --- Run inference ---
    with torch.no_grad():
        logits = model(tensor)
        probabilities = F.softmax(logits, dim=1).squeeze()

    # --- Build response ---
    pred_idx = torch.argmax(probabilities).item()
    pred_emotion = EmotionCNN.EMOTIONS[pred_idx]
    pred_confidence = probabilities[pred_idx].item()

    all_scores = {
        emotion: round(probabilities[i].item(), 4)
        for i, emotion in enumerate(EmotionCNN.EMOTIONS)
    }

    return PredictResponse(
        emotion=pred_emotion,
        confidence=round(pred_confidence, 4),
        all_scores=all_scores,
        face_box=[int(x), int(y), int(w), int(h)],
    )


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    """Simple health check endpoint."""
    return {"status": "ok", "model_loaded": model is not None}


# ---------------------------------------------------------------------------
# Serve frontend static files
# ---------------------------------------------------------------------------

# Serve index.html at root
@app.get("/")
async def serve_index():
    """Serve the frontend SPA."""
    return FileResponse(Path(__file__).parent / "static" / "index.html")


# Serve all other static assets (CSS, JS, images)
app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")
