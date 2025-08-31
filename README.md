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
-![ASL Alphabet Chart](https://www.lingvano.com/asl/wp-content/uploads/sites/3/2022/11/Sign_alphabet_chart_abc.jpg)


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
