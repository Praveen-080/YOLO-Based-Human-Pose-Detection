import cv2
import mediapipe as mp
import numpy as np
import pickle
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

IMG_SIZE = 128

# -----------------------------
# Rebuild SAME model architecture
# -----------------------------
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(128, 128, 1)),
    MaxPooling2D(2, 2),

    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    Flatten(),

    Dense(128, activation='relu'),
    Dropout(0.3),

    Dense(64, activation='relu'),
    Dropout(0.3),

    Dense(4, activation='softmax')
])

# Build model BEFORE loading weights
model.build((None, 128, 128, 1))

# Load weights (correct file)
model.load_weights("model.weights.h5")

# Load labels
with open("label_encoder.pkl", "rb") as f:
    label_encoder = pickle.load(f)

# -----------------------------
# MediaPipe
# -----------------------------
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

pose = mp_pose.Pose()

cap = cv2.VideoCapture(0, cv2.CAP_MSMF)

if not cap.isOpened():
    print("Camera failed")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb)

    prediction_text = "No Pose"

    if results.pose_landmarks:
        mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        blank = np.ones((480, 640, 3), dtype=np.uint8) * 255
        mp_drawing.draw_landmarks(blank, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        gray = cv2.cvtColor(blank, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (IMG_SIZE, IMG_SIZE))
        gray = gray / 255.0
        gray = gray.reshape(1, IMG_SIZE, IMG_SIZE, 1)

        pred = model.predict(gray, verbose=0)
        idx = np.argmax(pred)
        label = label_encoder.inverse_transform([idx])[0]
        conf = np.max(pred) * 100

        prediction_text = f"{label} ({conf:.1f}%)"

    cv2.putText(frame, prediction_text, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("AI Pose", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()