"""
FastAPI server for EmotionSense backend.
Serves static files and exposes /predict endpoint for emotion detection.
"""
import os
import io
import logging
from typing import List

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from PIL import Image
import cv2

try:
    import tensorflow as tf
    from tensorflow.keras.models import load_model
    TF_AVAILABLE = True
except Exception as e:
    TF_AVAILABLE = False
    print(f"Warning: TensorFlow not available: {e}")

# Setup logging
logging.basicConfig(level=logging.INFO)
LOG = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(title='EmotionSense API', version='1.0')

# Paths
HERE = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(HERE, 'static')
MODEL_PATH = os.path.abspath(os.path.join(HERE, '..', 'src', 'model.h5'))
CASCADE_PATH = os.path.abspath(os.path.join(HERE, '..', 'src', 'haarcascade_frontalface_default.xml'))

# Emotion labels (FER-2013 7-class)
EMO_LABELS = ["Angry", "Disgusted", "Fearful", "Happy", "Neutral", "Sad", "Surprised"]

# Global model and cascade
model = None
cascade = None


def build_default_model(input_shape=(48, 48, 1), num_classes=7):
    """Build a CNN architecture matching the trained model in src/emotions.py."""
    if not TF_AVAILABLE:
        return None
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dropout, Flatten, Dense

    m = Sequential([
        Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=input_shape),
        Conv2D(64, kernel_size=(3, 3), activation='relu'),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        Conv2D(128, kernel_size=(3, 3), activation='relu'),
        MaxPooling2D(pool_size=(2, 2)),
        Conv2D(128, kernel_size=(3, 3), activation='relu'),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        Flatten(),
        Dense(1024, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
    return m


def load_model_or_weights(path: str):
    """Try to load model; fall back to loading weights into default architecture."""
    global model

    if not TF_AVAILABLE:
        LOG.error('TensorFlow not available')
        return

    if not os.path.exists(path):
        LOG.error(f'Model file not found: {path}')
        return

    try:
        # Try to load full model
        LOG.info(f'Trying to load full model from {path}')
        model = load_model(path)
        LOG.info('✓ Loaded full model')
    except Exception as e:
        LOG.warning(f'Full model load failed with error: {e}')
        LOG.info('Attempting to load weights into default architecture')
        try:
            model = build_default_model()
            model.load_weights(path)
            LOG.info('✓ Loaded weights into default architecture')
        except Exception as e2:
            LOG.error(f'Weight loading failed: {e2}')
            model = None


def load_cascade(path: str):
    """Load Haar cascade for face detection."""
    global cascade

    if not os.path.exists(path):
        LOG.error(f'Cascade file not found: {path}')
        return

    try:
        cascade = cv2.CascadeClassifier(path)
        if cascade.empty():
            LOG.error('Cascade file is empty or invalid')
            cascade = None
        else:
            LOG.info(f'✓ Loaded Haar cascade from {path}')
    except Exception as e:
        LOG.error(f'Failed to load cascade: {e}')
        cascade = None


def pil_to_cv2(img):
    """Convert PIL image to OpenCV format."""
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


@app.on_event('startup')
async def startup_event():
    """Load model and cascade on startup."""
    LOG.info('============================================================')
    LOG.info('EmotionSense Server Starting')
    LOG.info('============================================================')

    load_model_or_weights(MODEL_PATH)
    load_cascade(CASCADE_PATH)

    LOG.info('Server ready')
    LOG.info('============================================================')


@app.get('/')
async def health_check():
    """Health check endpoint."""
    return {
        'status': 'ok',
        'model_loaded': model is not None,
        'cascade_loaded': cascade is not None
    }


@app.post('/predict')
async def predict(frame: UploadFile = File(...)):
    """
    Emotion detection endpoint.
    Accepts: multipart/form-data with 'frame' field containing an image.
    Returns: JSON with list of predictions (bbox, label, prob).
    """
    if model is None:
        raise HTTPException(status_code=503, detail='Model not loaded')
    if cascade is None:
        raise HTTPException(status_code=503, detail='Cascade not loaded')

    # Read and parse image
    try:
        contents = await frame.read()
        img = Image.open(io.BytesIO(contents)).convert('RGB')
    except Exception as e:
        raise HTTPException(status_code=400, detail=f'Invalid image: {str(e)}')

    # Convert to grayscale for face detection
    cv_img = pil_to_cv2(img)
    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=4, minSize=(20, 20))
    predictions: List[dict] = []

    # Predict emotion for each face
    for (x, y, w, h) in faces:
        try:
            roi = gray[y:y+h, x:x+w]
            roi = cv2.resize(roi, (48, 48), interpolation=cv2.INTER_AREA)
            roi = roi.astype('float32') / 255.0
            roi = np.expand_dims(roi, axis=-1)  # channel
            roi = np.expand_dims(roi, axis=0)   # batch

            probs = model.predict(roi, verbose=0)
            probs = probs.flatten()
            idx = int(np.argmax(probs))
            label = EMO_LABELS[idx] if idx < len(EMO_LABELS) else str(idx)
            prob = float(probs[idx])
        except Exception as e:
            LOG.exception(f'Prediction failed for one face: {e}')
            label = 'error'
            prob = 0.0

        predictions.append({
            'bbox': [int(x), int(y), int(w), int(h)],
            'label': label,
            'prob': prob
        })

    return JSONResponse({'predictions': predictions})


# Mount static files
if os.path.isdir(STATIC_DIR):
    app.mount('/static', StaticFiles(directory=STATIC_DIR), name='static')
    LOG.info(f'Mounted static files from {STATIC_DIR}')
else:
    LOG.warning(f'Static directory not found: {STATIC_DIR}')


if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='127.0.0.1', port=8000)
