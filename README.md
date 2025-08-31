# ASL Alphabet Predictor 

Real-time American Sign Language (ASL) alphabet prediction using a webcam, powered by **MediaPipe Hands**, **OpenCV**, and a **scikit-learn** model. This project extracts hand landmarks from live video, scales them, and predicts the corresponding ASL alphabet letter.

---

## ✨ Features

- 🎥 Real-time webcam inference (predict A–Z* letters)
- 🖐️ Robust hand landmark extraction with MediaPipe
- 🧠 pluggable ML model (`asl_model.pkl`) + feature scaler (`scaler.pkl`)
- 🗂️ Offline CSV logging for captured landmarks (optional, `landmarks.csv`)

---

## 🧰 Tech Stack

- Python 3.9–3.12
- OpenCV (`cv2`)
- MediaPipe
- scikit-learn (for training; loaded via `joblib`)
- numpy, pandas (optional utilities)
- joblib

---
## ASL Chart
-![ASL Alphabet Chart]([images/asl_chart.png](https://www.google.com/url?sa=i&url=https%3A%2F%2Fwww.lingvano.com%2Fasl%2Fblog%2Fsign-language-alphabet%2F&psig=AOvVaw1HR0ao50LS74dB9Q2q1jJU&ust=1756725333220000&source=images&cd=vfe&opi=89978449&ved=0CBIQjRxqFwoTCMis-fz1tI8DFQAAAAAdAAAAABAZ))


## ⚙️ Setup

```bash
# Create virtual environment
python -m venv venv
venv\Scripts\activate   # Windows
source venv/bin/activate # Mac/Linux

# Install dependencies
pip install opencv-python mediapipe scikit-learn joblib numpy
```
## Run
```bash
python predict_asl.py
```
- Press q to quit
- Ensure good lighting for best results
