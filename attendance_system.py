import os
import cv2
import torch
import numpy as np
import pandas as pd
import speech_recognition as sr
import pyttsx3
from datetime import datetime
from facenet_pytorch import MTCNN, InceptionResnetV1
from PIL import Image

device = "cuda" if torch.cuda.is_available() else "cpu"

mtcnn = MTCNN(image_size=160, margin=20, device=device)
resnet = InceptionResnetV1(pretrained="vggface2").eval().to(device)

data = np.load("face_embeddings.npz", allow_pickle=True)
known_embeddings = data["embeddings"]
known_names = data["names"]

ATTENDANCE_FILE = "attendance.csv"

engine = pyttsx3.init()

def speak(text):
    print("🔊", text)
    engine.say(text)
    engine.runAndWait()

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def recognize_face(frame):
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    face = mtcnn(img)
    if face is None:
        return None, None

    face = face.unsqueeze(0).to(device)

    with torch.no_grad():
        embedding = resnet(face).cpu().numpy()[0]

    best_score = -1
    best_match = None

    for i, known_emb in enumerate(known_embeddings):
        score = cosine_similarity(embedding, known_emb)
        if score > best_score:
            best_score = score
            best_match = known_names[i]

    return best_match, best_score

def listen_roll():
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        speak("Please speak your roll number")
        print("🎤 Listening...")
        audio = recognizer.listen(source)

    try:
        text = recognizer.recognize_google(audio)
        text = text.strip().replace(" ", "")
        print("✅ Spoken:", text)
        return text
    except:
        speak("Sorry, I could not understand. Try again.")
        return None

def mark_attendance(roll):
    now = datetime.now()
    date = now.strftime("%Y-%m-%d")
    time = now.strftime("%H:%M:%S")

    if (not os.path.exists(ATTENDANCE_FILE)) or os.stat(ATTENDANCE_FILE).st_size == 0:
        df = pd.DataFrame(columns=["Roll", "Date", "Time", "Status"])
        df.to_csv(ATTENDANCE_FILE, index=False)

    df = pd.read_csv(ATTENDANCE_FILE)

    if ((df["Roll"] == roll) & (df["Date"] == date)).any():
        speak("Attendance already marked today")
        return False

    new_row = {"Roll": roll, "Date": date, "Time": time, "Status": "Present"}
    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    df.to_csv(ATTENDANCE_FILE, index=False)

    speak(f"Attendance marked for roll {roll}")
    print("✅ Attendance marked successfully")
    return True

SIMILARITY_THRESHOLD = 0.75

cap = cv2.VideoCapture(0)

speak("Smart Attendance System Started. Look at the camera.")

marked_today = set()
current_date = datetime.now().strftime("%Y-%m-%d")

COOLDOWN_FRAMES = 50
cooldown = 0

while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)
    if not ret:
        break

    new_date = datetime.now().strftime("%Y-%m-%d")
    if new_date != current_date:
        marked_today.clear()
        current_date = new_date
        speak("New day detected. Attendance reset.")

    if cooldown > 0:
        cooldown -= 1

    name, score = recognize_face(frame)

    if name is not None:
        cv2.putText(frame, f"Detected: {name} ({score:.2f})", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        if score > SIMILARITY_THRESHOLD and name not in marked_today and cooldown == 0:
            speak(f"Face matched with roll {name}")

            spoken_roll = listen_roll()

            if spoken_roll == name:
                success = mark_attendance(name)
                if success:
                    marked_today.add(name)
                cooldown = COOLDOWN_FRAMES
            else:
                speak("Face and voice mismatch. Attendance rejected.")
                cooldown = COOLDOWN_FRAMES

    else:
        cv2.putText(frame, "No Face Detected", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    cv2.imshow("Smart Attendance (Face + Voice)", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()