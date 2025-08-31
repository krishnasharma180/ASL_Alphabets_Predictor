import cv2
import mediapipe as mp
import joblib

# Threshold for stable predictions
thresh = 5          
stable_count = 0     
prev_pred = ""       
current_pred = ""    

# MediaPipe Hands
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    min_detection_confidence=0.5,
    max_num_hands=1
)

# Load scaler and model
scaler = joblib.load('scaler.pkl')
model = joblib.load('asl_model.pkl')

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(frame_rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Collect landmark data
            landmarks = []
            for lm in hand_landmarks.landmark:
                landmarks += [lm.x, lm.y, lm.z]

            if landmarks:
                # Scale + Predict
                landmarks_scaled = scaler.transform([landmarks])
                prediction = model.predict(landmarks_scaled)
                candidate_pred = prediction[0]

                # Stabilize prediction
                if candidate_pred == prev_pred:
                    stable_count += 1
                else:
                    stable_count = 0
                    prev_pred = candidate_pred

                # Update only if stable for enough frames
                if stable_count >= thresh:
                    current_pred = candidate_pred
                    stable_count = 0  

    # Display prediction
    if current_pred:
        cv2.putText(frame, f"Prediction: {current_pred}",
                    (10, 70), cv2.FONT_HERSHEY_PLAIN, 3, (54, 55, 48), 3)

    # Show webcam feed
    cv2.imshow("ASL Alphabet Predictor", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
hands.close()
print("Camera closed")
