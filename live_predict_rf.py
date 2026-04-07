import cv2
import mediapipe as mp
import numpy as np
import joblib
from collections import deque, Counter

# Load model + encoder
model = joblib.load("posture_rf_model.pkl")
label_encoder = joblib.load("posture_label_encoder.pkl")

# MediaPipe Pose
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose()

# Landmark indices used during training
selected_landmarks = [
    11, 12,   # shoulders
    13, 14,   # elbows
    15, 16,   # wrists
    23, 24,   # hips
    25, 26,   # knees
    27, 28    # ankles
]

# Prediction smoothing
prediction_history = deque(maxlen=10)

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(image_rgb)

    predicted_label = "No Pose Detected"
    confidence_text = ""
    warning_text = ""

    if results.pose_landmarks:
        landmarks = results.pose_landmarks.landmark
        features = []

        visible_count = 0

        for idx in selected_landmarks:
            lm = landmarks[idx]
            features.extend([lm.x, lm.y, lm.z])

            if lm.visibility > 0.5:
                visible_count += 1

        # Check if enough body parts are visible
        if visible_count >= 8:
            X_input = np.array(features).reshape(1, -1)

            # Predict class
            pred = model.predict(X_input)[0]
            predicted_label = label_encoder.inverse_transform([pred])[0]

            # Predict confidence
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(X_input)[0]
                confidence = np.max(probs) * 100
                confidence_text = f"Confidence: {confidence:.1f}%"

            # Smooth prediction
            prediction_history.append(predicted_label)
            predicted_label = Counter(prediction_history).most_common(1)[0][0]
        else:
            warning_text = "Show full body in frame"

        # Draw skeleton
        mp_drawing.draw_landmarks(
            frame,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS
        )
    else:
        warning_text = "No pose detected"

    # Show prediction
    cv2.putText(
        frame,
        f"Prediction: {predicted_label}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    # Show confidence
    if confidence_text:
        cv2.putText(
            frame,
            confidence_text,
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 0),
            2
        )

    # Show warning
    if warning_text:
        cv2.putText(
            frame,
            warning_text,
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

    cv2.imshow("Live Posture Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()