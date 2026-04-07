import cv2
import mediapipe as mp
import csv
import os

# MediaPipe setup
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose()

# Landmarks used in training
selected_landmarks = [
    11, 12,   # shoulders
    13, 14,   # elbows
    15, 16,   # wrists
    23, 24,   # hips
    25, 26,   # knees
    27, 28    # ankles
]

# Ask user for label
label = input("Enter pose label (standing / sitting / squat / stretch / arm_raise): ").strip()

# Output CSV
csv_file = "custom_pose_data.csv"

# Create CSV header if file doesn't exist
if not os.path.exists(csv_file):
    header = []
    joint_names = [
        "left_shoulder", "right_shoulder",
        "left_elbow", "right_elbow",
        "left_wrist", "right_wrist",
        "left_hip", "right_hip",
        "left_knee", "right_knee",
        "left_ankle", "right_ankle"
    ]

    for joint in joint_names:
        header.extend([f"{joint}_x", f"{joint}_y", f"{joint}_z"])

    header.append("label")

    with open(csv_file, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam")
    exit()

sample_count = 0
max_samples = 30

print(f"\nCollecting data for: {label}")
print("Press 's' to save a sample")
print("Press 'q' to quit\n")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(image_rgb)

    status_text = f"{label} | Saved: {sample_count}/{max_samples}"

    if results.pose_landmarks:
        landmarks = results.pose_landmarks.landmark
        features = []

        visible_count = 0

        for idx in selected_landmarks:
            lm = landmarks[idx]
            features.extend([lm.x, lm.y, lm.z])

            if lm.visibility > 0.5:
                visible_count += 1

        mp_drawing.draw_landmarks(
            frame,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS
        )

        if visible_count >= 8:
            cv2.putText(frame, "Pose Detected", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('s'):
                with open(csv_file, mode="a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(features + [label])

                sample_count += 1
                print(f"Saved sample {sample_count}/{max_samples}")

        else:
            cv2.putText(frame, "Show full body", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    else:
        cv2.putText(frame, "No Pose Detected", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    cv2.putText(frame, status_text, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

    cv2.imshow("Collect Pose Data", frame)

    if sample_count >= max_samples:
        print(f"\nDone collecting {label} samples!")
        break

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()