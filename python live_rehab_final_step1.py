import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import pickle
from collections import Counter, deque

# ==============================
# LOAD MODEL + LABEL ENCODER
# ==============================
with open("rehab_rf_model_v3.pkl", "rb") as f:
    model = pickle.load(f)

with open("rehab_label_encoder_v3.pkl", "rb") as f:
    label_encoder = pickle.load(f)

# ==============================
# EXERCISE MODE SELECTION
# ==============================
print("\nChoose Exercise Mode:")
print("1 = Arm Raise")
print("2 = Knee Extension")
print("3 = Sit To Stand")

choice = input("Enter choice (1/2/3): ").strip()

exercise_map = {
    "1": "Arm Raise",
    "2": "Knee Extension",
    "3": "Sit To Stand"
}

if choice not in exercise_map:
    print("Invalid choice. Defaulting to Sit To Stand.")
    selected_exercise = "Sit To Stand"
else:
    selected_exercise = exercise_map[choice]

print(f"\nSelected Exercise: {selected_exercise}")

allowed_labels = [
    f"{selected_exercise} Correct",
    f"{selected_exercise} Incorrect"
]

print("Allowed predictions:", allowed_labels)

# ==============================
# MEDIAPIPE SETUP
# ==============================
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# ==============================
# HELPER FUNCTIONS
# ==============================
def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    ba = a - b
    bc = c - b

    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    cosine_angle = np.clip(cosine_angle, -1.0, 1.0)

    angle = np.degrees(np.arccos(cosine_angle))
    return angle


def extract_features(landmarks):
    selected_landmarks = [
        11, 12,   # shoulders
        13, 14,   # elbows
        15, 16,   # wrists
        23, 24,   # hips
        25, 26,   # knees
        27, 28    # ankles
    ]

    features = []

    for idx in selected_landmarks:
        lm = landmarks[idx]
        features.extend([lm.x, lm.y, lm.z])

    # Left side
    l_shoulder = [landmarks[11].x, landmarks[11].y]
    l_elbow    = [landmarks[13].x, landmarks[13].y]
    l_wrist    = [landmarks[15].x, landmarks[15].y]
    l_hip      = [landmarks[23].x, landmarks[23].y]
    l_knee     = [landmarks[25].x, landmarks[25].y]
    l_ankle    = [landmarks[27].x, landmarks[27].y]

    # Right side
    r_shoulder = [landmarks[12].x, landmarks[12].y]
    r_elbow    = [landmarks[14].x, landmarks[14].y]
    r_wrist    = [landmarks[16].x, landmarks[16].y]
    r_hip      = [landmarks[24].x, landmarks[24].y]
    r_knee     = [landmarks[26].x, landmarks[26].y]
    r_ankle    = [landmarks[28].x, landmarks[28].y]

    # Angles
    left_elbow_angle = calculate_angle(l_shoulder, l_elbow, l_wrist)
    right_elbow_angle = calculate_angle(r_shoulder, r_elbow, r_wrist)

    left_shoulder_angle = calculate_angle(l_elbow, l_shoulder, l_hip)
    right_shoulder_angle = calculate_angle(r_elbow, r_shoulder, r_hip)

    left_knee_angle = calculate_angle(l_hip, l_knee, l_ankle)
    right_knee_angle = calculate_angle(r_hip, r_knee, r_ankle)

    left_hip_angle = calculate_angle(l_shoulder, l_hip, l_knee)
    right_hip_angle = calculate_angle(r_shoulder, r_hip, r_knee)

    angle_features = [
        left_elbow_angle,
        right_elbow_angle,
        left_shoulder_angle,
        right_shoulder_angle,
        left_knee_angle,
        right_knee_angle,
        left_hip_angle,
        right_hip_angle
    ]

    features.extend(angle_features)

    return features


def check_required_visibility(landmarks, exercise_name, threshold=0.60):
    """
    Check if required body joints are visible enough
    """
    visibility_map = {
        "Arm Raise": [11, 12, 13, 14, 15, 16, 23, 24],          # shoulders, elbows, wrists, hips
        "Knee Extension": [23, 24, 25, 26, 27, 28],             # hips, knees, ankles
        "Sit To Stand": [11, 12, 23, 24, 25, 26, 27, 28]        # shoulders, hips, knees, ankles
    }

    required_indices = visibility_map[exercise_name]

    visibilities = [landmarks[idx].visibility for idx in required_indices]
    avg_visibility = np.mean(visibilities)

    all_visible = all(v > threshold for v in visibilities)

    return all_visible, avg_visibility, visibilities


# Feature column names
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

angle_columns = [
    "left_elbow_angle",
    "right_elbow_angle",
    "left_shoulder_angle",
    "right_shoulder_angle",
    "left_knee_angle",
    "right_knee_angle",
    "left_hip_angle",
    "right_hip_angle"
]

feature_columns.extend(angle_columns)

# ==============================
# PREDICTION SMOOTHING
# ==============================
prediction_history = deque(maxlen=10)
confidence_history = deque(maxlen=10)

# ==============================
# START WEBCAM
# ==============================
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam")
    exit()

print("\nStarting webcam...")
print("Press Q to quit.\n")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(image_rgb)

    display_prediction = "No Pose"
    display_confidence = 0.0
    status_color = (0, 0, 255)
    warning_text = ""

    if results.pose_landmarks:
        landmarks = results.pose_landmarks.landmark

        mp_drawing.draw_landmarks(
            frame,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=2, circle_radius=3),
            mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=3)
        )

        # -----------------------------
        # FULL BODY VISIBILITY CHECK
        # -----------------------------
        body_ok, avg_vis, vis_list = check_required_visibility(landmarks, selected_exercise, threshold=0.60)

        if not body_ok:
            display_prediction = "Show Full Body"
            display_confidence = avg_vis * 100
            status_color = (0, 0, 255)

            if selected_exercise in ["Knee Extension", "Sit To Stand"]:
                warning_text = "Make sure hips, knees, and ankles are visible"
            else:
                warning_text = "Make sure shoulders, elbows, wrists, and hips are visible"

            # Clear history so stale predictions don't remain
            prediction_history.clear()
            confidence_history.clear()

        else:
            # -----------------------------
            # NORMAL PREDICTION
            # -----------------------------
            features = extract_features(landmarks)
            X_live = pd.DataFrame([features], columns=feature_columns)

            probs = model.predict_proba(X_live)[0]
            class_names = label_encoder.classes_

            filtered = []
            for cls_name, prob in zip(class_names, probs):
                if cls_name in allowed_labels:
                    filtered.append((cls_name, prob))

            if len(filtered) > 0:
                best_label, best_prob = max(filtered, key=lambda x: x[1])

                prediction_history.append(best_label)
                confidence_history.append(best_prob)

                smoothed_prediction = Counter(prediction_history).most_common(1)[0][0]
                smoothed_confidence = np.mean(confidence_history)

                display_prediction = smoothed_prediction
                display_confidence = smoothed_confidence * 100

                if "Correct" in display_prediction:
                    status_color = (0, 255, 0)
                else:
                    status_color = (0, 165, 255)

    # ==============================
    # UI PANEL
    # ==============================
    cv2.rectangle(frame, (0, 0), (w, 160), (30, 30, 30), -1)

    cv2.putText(frame, "AI Rehab Exercise Correction System",
                (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.putText(frame, f"Exercise: {selected_exercise}",
                (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    short_pred = display_prediction.replace(selected_exercise + " ", "")
    cv2.putText(frame, f"Status: {short_pred}",
                (20, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.9, status_color, 2)

    cv2.putText(frame, f"Confidence / Visibility: {display_confidence:.1f}%",
                (20, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    if warning_text:
        cv2.putText(frame, warning_text,
                    (20, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2)

    cv2.putText(frame, "Press Q to quit",
                (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

    cv2.imshow("AI Rehab Exercise Correction System", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()