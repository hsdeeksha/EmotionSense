# EmotionSense

A comprehensive emotion detection system that uses deep learning to classify facial expressions into 7 emotion categories: Angry, Disgusted, Fearful, Happy, Neutral, Sad, and Surprised.

![Emotion Detection Demo](imgs/accuracy.png)

## 🎯 Features

- **Real-time Emotion Detection**: Live webcam-based emotion recognition with face detection
- **7 Emotion Categories**: Classifies emotions using a trained Convolutional Neural Network
- **Multiple Interfaces**: Command-line tool for training and testing, plus a modern web application
- **REST API**: FastAPI-based backend for easy integration with other applications
- **Face Detection**: OpenCV Haar cascades for accurate face localization
- **Model Training**: Enhanced CNN with data augmentation, early stopping, and learning rate scheduling
- **Web UI**: Responsive interface with live camera feed and real-time emotion overlays

## 🏗️ Architecture

```
Emotion-detection/
├── src/
│   ├── emotions.py              # Main emotion detection model and CLI
│   ├── dataset_prepare.py       # Data preprocessing utilities
│   ├── model.h5                 # Pre-trained model weights
│   └── haarcascade_frontalface_default.xml  # Face detection cascade
├── web/
│   ├── server.py                # FastAPI web server
│   └── static/
│       └── index.html           # Web interface
├── imgs/
│   └── accuracy.png             # Performance visualization
├── requirements.txt             # Python dependencies
├── README.md                    # Project documentation
├── LICENSE                      # MIT License
└── .gitignore                   # Git ignore rules
```

## 🚀 Quick Start

### Prerequisites
- Python 3.7+
- Webcam (for real-time detection)

### Installation

1. **Clone the repository:**
```bash
git clone https://github.com/hsdeeksha/EmotionSense.git
cd emotion-detection
```

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

## 📖 Usage

### Command Line Interface

#### Training the Model
```bash
cd src
python emotions.py --mode train
```
- Uses data augmentation (rotation, zoom, shear, horizontal flip)
- Implements early stopping and learning rate reduction
- Saves the best model weights automatically

#### Real-time Webcam Detection
```bash
cd src
python emotions.py --mode display
```
- Press 'q' to quit the application
- Displays emotion labels on detected faces

### Web Application

1. **Start the FastAPI server:**
```bash
python web/server.py
```

2. **Open your browser:**
Navigate to `http://127.0.0.1:8000/static/index.html`

3. **Start detection:**
- Click "Start Camera" to begin real-time emotion detection
- View live predictions in the sidebar
- Face bounding boxes and emotion labels overlay the video feed

## 🔌 REST API

The FastAPI backend provides the following endpoints:

### Health Check
```http
GET /
```
**Response:**
```json
{
  "status": "ok",
  "model_loaded": true,
  "cascade_loaded": true
}
```

### Emotion Prediction
```http
POST /predict
Content-Type: multipart/form-data

frame: <image_file>
```

**Response:**
```json
{
  "predictions": [
    {
      "bbox": [120, 80, 150, 150],
      "label": "Happy",
      "prob": 0.87
    }
  ]
}
```

### API Usage Example
```python
import requests

# Health check
response = requests.get("http://127.0.0.1:8000/")
print(response.json())

# Prediction
files = {'frame': open('face.jpg', 'rb')}
response = requests.post("http://127.0.0.1:8000/predict", files=files)
predictions = response.json()['predictions']
```

## 🧠 Model Architecture

### CNN Architecture
- **Input**: 48×48 grayscale face images
- **Layers**: 4 convolutional layers with max pooling and dropout
- **Output**: Probability distribution over 7 emotion classes
- **Face Detection**: OpenCV Haar cascades for face localization

### Training Configuration
- **Dataset**: FER-2013 (35,887 training images, 7,178 test images)
- **Batch Size**: 32
- **Epochs**: Up to 100 (with early stopping)
- **Optimizer**: Adam (lr=0.001, decay=1e-6)
- **Loss**: Categorical cross-entropy
- **Augmentation**: Rotation, zoom, shear, horizontal flip

### Data Preparation
The `dataset_prepare.py` script converts the FER-2013 CSV format to image directories:
```bash
python src/dataset_prepare.py
```

## 📊 Performance

- **Accuracy**: ~63% on test set (original model)
- **Enhanced Model**: Improved performance with data augmentation and regularization
- **Real-time Processing**: ~250ms prediction intervals in web interface

## 🛠️ Dependencies

```
numpy>=1.22.0
opencv-python>=4.5.5
tensorflow==2.9.3
fastapi>=0.68.0
uvicorn[standard]>=0.15.0
pillow>=8.0.0
matplotlib>=3.5.0
```

## 🎨 Web Interface Features

- **Responsive Design**: Works on desktop and mobile devices
- **Real-time Processing**: Live camera feed with emotion overlays
- **Visual Feedback**: Face bounding boxes and confidence scores
- **Prediction Display**: Real-time emotion predictions in sidebar
- **Camera Controls**: Start/stop camera functionality

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Dataset**: FER-2013 from Kaggle
- **Face Detection**: OpenCV Haar cascades
- **Deep Learning Framework**: TensorFlow/Keras
- **Web Framework**: FastAPI
