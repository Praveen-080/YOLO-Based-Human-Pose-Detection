import cv2
import pickle
import numpy as np
import mediapipe as mp

from collections import deque, Counter

# =========================================================
# LOAD RANDOM FOREST MODEL
# =========================================================
print("Loading Random Forest rehab model...")

with open("rehab_rf_model_v3.pkl", "rb") as f:
    model = pickle.load(f)

with open("rehab_label_encoder_v3.pkl", "rb") as f:
    label_encoder = pickle.load(f)

print("Model loaded successfully!")
print("Classes:", list(label_encoder.classes_))
print("Expected features:", model.n_features_in_)

# =========================================================
# EXERCISE MODE SELECTION
# =========================================================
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

# =========================================================
# MEDIAPIPE SETUP
# =========================================================
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# =========================================================
# CONFIG
# 11 landmarks × 4 values = 44 features
# =========================================================
selected_landmarks = [
    0,   # nose
    11, 12,   # shoulders
    13, 14,   # elbows
    15, 16,   # wrists
    23, 24,   # hips
    29, 30    # heels
]

prediction_history = deque(maxlen=10)
confidence_history = deque(maxlen=10)

# =========================================================
# HELPERS
# =========================================================
def extract_features(landmarks):
    features = []
    for idx in selected_landmarks:
        lm = landmarks[idx]
        features.extend([lm.x, lm.y, lm.z, lm.visibility])  # 4 values each
    return np.array(features, dtype=np.float32)


def check_required_visibility(landmarks, exercise_name, threshold=0.60):
    visibility_map = {
        "Arm Raise": [11, 12, 13, 14, 15, 16, 23, 24],
        "Knee Extension": [23, 24, 25, 26, 27, 28],
        "Sit To Stand": [11, 12, 23, 24, 25, 26, 27, 28]
    }

    required_indices = visibility_map[exercise_name]
    visibilities = [landmarks[idx].visibility for idx in required_indices]

    avg_visibility = np.mean(visibilities)
    all_visible = all(v > threshold for v in visibilities)

    return all_visible, avg_visibility


def predict_pose(features):
    X_live = np.expand_dims(features, axis=0)

    probs = model.predict_proba(X_live)[0]
    class_names = label_encoder.classes_

    filtered = []
    for cls_name, prob in zip(class_names, probs):
        if cls_name in allowed_labels:
            filtered.append((cls_name, prob))

    if len(filtered) == 0:
        return "Unknown", 0.0

    best_label, best_prob = max(filtered, key=lambda x: x[1])
    return best_label, best_prob

# =========================================================
# START WEBCAM
# =========================================================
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

        body_ok, avg_vis = check_required_visibility(
            landmarks,
            selected_exercise,
            threshold=0.60
        )

        if not body_ok:
            display_prediction = "Show Full Body"
            display_confidence = avg_vis * 100
            status_color = (0, 0, 255)

            if selected_exercise in ["Knee Extension", "Sit To Stand"]:
                warning_text = "Make sure hips, knees, and ankles are visible"
            else:
                warning_text = "Make sure shoulders, elbows, wrists, and hips are visible"

            prediction_history.clear()
            confidence_history.clear()

        else:
            features = extract_features(landmarks)

            best_label, best_prob = predict_pose(features)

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

    # =========================================================
    # UI PANEL
    # =========================================================
    cv2.rectangle(frame, (0, 0), (w, 180), (30, 30, 30), -1)

    cv2.putText(frame, "AI Rehab Exercise Correction System (Stable RF)",
                (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)

    cv2.putText(frame, f"Exercise: {selected_exercise}",
                (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    short_pred = display_prediction.replace(selected_exercise + " ", "")
    cv2.putText(frame, f"Status: {short_pred}",
                (20, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.9, status_color, 2)

    cv2.putText(frame, f"Confidence: {display_confidence:.1f}%",
                (20, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    if warning_text:
        cv2.putText(frame, warning_text,
                    (20, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2)

    cv2.putText(frame, "Press Q to quit",
                (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

    cv2.imshow("AI Rehab Exercise Correction System (Stable RF)", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()