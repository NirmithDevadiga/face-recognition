#  Real-Time Face Emotion Recognition

A full-stack web application that detects facial emotions in real-time using your webcam. Built with **FastAPI**, **PyTorch**, and **OpenCV**.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-009688?logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-5C3EE8?logo=opencv&logoColor=white)

---

##  Features

- **Real-time webcam** emotion detection at ~2 FPS
- **7 emotion classes** — Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral
- **Face bounding box** overlay with glowing corner markers
- **Animated confidence bars** for all emotions
- **Premium dark-mode UI** with glassmorphism design
- **Graceful error handling** — no crash on missing faces or bad frames
- **Fully portable** — all paths are relative, no hardcoded directories

---

##  Project Structure

```
Face_Emotion_project/
├── main.py                       # FastAPI backend server
├── model.py                      # PyTorch CNN model definition
├── requirements.txt              # Python dependencies
├── README.md                     # This file
├── models/
│   └── best_fer2013_weights.pkl  # Pre-trained model weights (FER-2013)
└── static/
    ├── index.html                # Frontend page
    ├── style.css                 # Dark-mode glassmorphism styles
    └── app.js                    # Webcam capture & prediction logic
```

---

##  Quick Start

### 1. Clone / Download the project

```bash
cd Face_Emotion_project
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> ** Tip:** For a smaller install (CPU-only PyTorch), run:
> ```bash
> pip install torch --index-url https://download.pytorch.org/whl/cpu
> pip install fastapi uvicorn[standard] opencv-python-headless numpy
> ```

### 3. Start the server

```bash
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

### 4. Open in browser

Navigate to **http://127.0.0.1:8000** and click **"Start Camera"**.

---

## Model Architecture

Custom CNN trained on the [FER-2013](https://www.kaggle.com/datasets/msambare/fer2013) :

| Block | Layers | Output |
|---|---|---|
| Input | — | 1 × 48 × 48 |
| Block 1 | Conv2d(1→64) → BN → ReLU → Conv2d(64→64) → BN → ReLU → MaxPool → Dropout | 64 × 24 × 24 |
| Block 2 | Conv2d(64→128) → BN → ReLU → Conv2d(128→128) → BN → ReLU → MaxPool → Dropout | 128 × 12 × 12 |
| Block 3 | Conv2d(128→256) → BN → ReLU → Conv2d(256→256) → BN → ReLU → MaxPool → Dropout | 256 × 6 × 6 |
| Classifier | Flatten → Linear(9216→1024) → BN → ReLU → Dropout → Linear(1024→7) | 7 classes |

---

##  API Reference

### `GET /health`

Health check endpoint.

```json
{ "status": "ok", "model_loaded": true }
```

### `POST /predict`

Predict emotion from a base64-encoded image frame.

**Request:**
```json
{ "image": "<base64-encoded JPEG>" }
```

**Response (face detected):**
```json
{
  "emotion": "Happy",
  "confidence": 0.94,
  "all_scores": {
    "Angry": 0.01, "Disgust": 0.005, "Fear": 0.02,
    "Happy": 0.94, "Sad": 0.01, "Surprise": 0.01, "Neutral": 0.005
  },
  "face_box": [215, 128, 211, 211],
  "message": null
}
```

**Response (no face):**
```json
{
  "emotion": null,
  "confidence": 0.0,
  "message": "No face detected"
}
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Backend | Python, FastAPI, Uvicorn |
| ML Model | PyTorch (CPU inference) |
| Face Detection | OpenCV Haar Cascades |
| Frontend | HTML5, CSS3, Vanilla JavaScript |
| Fonts | Google Fonts (Inter) |

---

##  Troubleshooting

| Issue | Solution |
|---|---|
| `ModuleNotFoundError: No module named 'torch'` | Run `pip install torch --index-url https://download.pytorch.org/whl/cpu` |
| `FileNotFoundError: Model weights not found` | Ensure `best_fer2013_weights.pkl` is in the `models/` directory |
| Camera not working | Grant camera permissions in your browser. Use Chrome or Edge. |
| `Address already in use` | Another process is using port 8000. Use `--port 8001` instead |
| Slow predictions | CPU inference takes ~100–200ms per frame. This is expected. |

---

##  License

This project is for educational and personal use.
