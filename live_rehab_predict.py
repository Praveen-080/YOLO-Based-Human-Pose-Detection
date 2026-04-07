import cv2
import mediapipe as mp
import pickle
import pandas as pd
from collections import deque

# =========================
# LOAD MODEL + ENCODER
# =========================
with open("rehab_rf_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("rehab_label_encoder.pkl", "rb") as f:
    label_encoder = pickle.load(f)

# =========================
# MEDIAPIPE SETUP
# =========================
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose()

# =========================
# LANDMARKS USED IN TRAINING
# =========================
selected_landmarks = [
    11, 12,   # shoulders
    13, 14,   # elbows
    15, 16,   # wrists
    23, 24,   # hips
    25, 26,   # knees
    27, 28    # ankles
]

# =========================
# FEATURE COLUMN NAMES
# =========================
feature_columns = []

joint_names = [
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
    "left_hip", "right_hip",
    "left_knee", "right_knee",
    "left_ankle", "right_ankle"
]

for joint in joint_names:
    feature_columns.extend([f"{joint}_x", f"{joint}_y", f"{joint}_z"])

# =========================
# PREDICTION SMOOTHING BUFFER
# =========================
prediction_buffer = deque(maxlen=10)

# =========================
# OPEN WEBCAM
# =========================
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam")
    exit()

print("Press 'q' to quit")

# =========================
# MAIN LOOP
# =========================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(image_rgb)

    prediction_text = "No Pose Detected"
    confidence_text = ""
    color = (0, 255, 255)  # yellow default

    if results.pose_landmarks:
        landmarks = results.pose_landmarks.landmark
        features = []

        visible_count = 0

        for idx in selected_landmarks:
            lm = landmarks[idx]
            features.extend([lm.x, lm.y, lm.z])

            if lm.visibility > 0.5:
                visible_count += 1

        # Draw pose landmarks
        mp_drawing.draw_landmarks(
            frame,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS
        )

        # Only predict if enough landmarks are visible
        if visible_count >= 8:
            input_df = pd.DataFrame([features], columns=feature_columns)

            # Predict class
            prediction = model.predict(input_df)[0]
            prediction_buffer.append(prediction)

            # Smooth prediction using majority vote
            final_pred = max(set(prediction_buffer), key=prediction_buffer.count)
            predicted_label = label_encoder.inverse_transform([final_pred])[0]

            # Confidence
            probabilities = model.predict_proba(input_df)[0]
            confidence = max(probabilities) * 100

            # Clean label display
            display_label = predicted_label.replace("_", " ")

            if confidence < 60:
                prediction_text = "Uncertain..."
                confidence_text = f"Confidence: {confidence:.1f}%"
                color = (0, 255, 255)  # yellow
            else:
                prediction_text = display_label
                confidence_text = f"Confidence: {confidence:.1f}%"

                if "Incorrect" in predicted_label:
                    color = (0, 0, 255)  # red
                else:
                    color = (0, 255, 0)  # green

        else:
            prediction_text = "Show full body"
            confidence_text = ""
            color = (0, 165, 255)  # orange

    # =========================
    # UI OVERLAY
    # =========================
    cv2.rectangle(frame, (10, 10), (500, 100), (0, 0, 0), -1)

    cv2.putText(frame, prediction_text, (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    cv2.putText(frame, confidence_text, (20, 85),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.imshow("Live Rehab Posture Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# =========================
# CLEANUP
# =========================
cap.release()
cv2.destroyAllWindows()