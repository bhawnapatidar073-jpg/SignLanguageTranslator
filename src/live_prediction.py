
import cv2
import mediapipe as mp
import numpy as np
import joblib
import pandas as pd

# Load trained model
model_data = joblib.load("models/gesture_model.pkl")
model = model_data["model"]
feature_columns = model_data["feature_columns"]

# MediaPipe setup
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Webcam start
cap = cv2.VideoCapture(0)

print("Live Sign Language Recognition Started!")
print("Press Q to exit.")

while True:

    success, frame = cap.read()

    if not success:
        print("Webcam not working!")
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            # Extract landmark coordinates
            wrist = hand_landmarks.landmark[0]

            features = []

            coordinates = []

            for landmark in hand_landmarks.landmark:

                x = landmark.x - wrist.x
                y = landmark.y - wrist.y
                z = landmark.z - wrist.z

                coordinates.append([x, y, z])

            # Normalize features exactly as training data
            scale = max(
                max(abs(p[0]) for p in coordinates),
                max(abs(p[1]) for p in coordinates),
                1e-6
            )

            for x, y, z in coordinates:
                features.extend([
                    x / scale,
                    y / scale,
                    z / scale
                ])

            # Predict gesture
            prediction = model.predict(
                pd.DataFrame([features], columns=feature_columns)
            )[0]

            # Display prediction
            cv2.putText(
                frame,
                f"Predicted Gesture: {prediction}",
                (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

    cv2.imshow("Sign Language Translator", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
hands.close()
cv2.destroyAllWindows()
