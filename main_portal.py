import os
import cv2
import torch
import numpy as np
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk
from datetime import datetime
from facenet_pytorch import MTCNN, InceptionResnetV1
import threading
import pandas as pd
import speech_recognition as sr
import pyttsx3
import mediapipe as mp
import math
import random
import warnings
warnings.filterwarnings("ignore")

device = "cuda" if torch.cuda.is_available() else "cpu"


DATASET_PATH = "dataset"
CAPTURE_LIMIT = 10
ATTENDANCE_FILE = "attendance.csv"

SIMILARITY_THRESHOLD = 0.80
FRAME_PROCESS_INTERVAL = 10
COOLDOWN_FRAMES = 30

CAM_WIDTH = 620
CAM_HEIGHT = 390

REQUIRED_BLINKS = 2
BLINK_THRESHOLD = 0.23
REQUIRED_CHALLENGES = 2 

mtcnn = MTCNN(image_size=160, margin=20, device=device)
resnet = InceptionResnetV1(pretrained="vggface2").eval().to(device)

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

UPPER_LIP = 13
LOWER_LIP = 14
REQUIRED_CHALLENGES = 2

def speak(text):
    print("🔊", text)
    engine = pyttsx3.init()
    engine.stop()
    engine.say(text)
    engine.runAndWait()

def listen_roll():
    r = sr.Recognizer()
    with sr.Microphone() as source:
        print("🎤 Listening...")
        r.adjust_for_ambient_noise(source, duration=0.15)

        try:
            audio = r.listen(source, timeout=2.5, phrase_time_limit=3)
        except sr.WaitTimeoutError:
            return None 
        
    try:
        text = r.recognize_google(audio)
        cleaned = text.strip().replace(" ", "")
        return cleaned if cleaned else None
    except:
        return None

def euclidean(p1, p2):
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

def eye_aspect_ratio(eye_points):
    A = euclidean(eye_points[1], eye_points[5])
    B = euclidean(eye_points[2], eye_points[4])
    C = euclidean(eye_points[0], eye_points[3])
    return (A + B) / (2.0 * C)

def detect_blink(frame, blink_counter, eye_closed):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if not results.multi_face_landmarks:
        return blink_counter, eye_closed

    h, w, _ = frame.shape
    landmarks = results.multi_face_landmarks[0].landmark

    left_eye = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in LEFT_EYE]
    right_eye = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in RIGHT_EYE]

    left_ear = eye_aspect_ratio(left_eye)
    right_ear = eye_aspect_ratio(right_eye)
    ear = (left_ear + right_ear) / 2.0

    if ear < BLINK_THRESHOLD and not eye_closed:
        eye_closed = True

    elif ear >= BLINK_THRESHOLD and eye_closed:
        blink_counter += 1
        eye_closed = False

    return blink_counter, eye_closed

def detect_head_turn(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if not results.multi_face_landmarks:
        return None

    h, w, _ = frame.shape
    landmarks = results.multi_face_landmarks[0].landmark

    nose = landmarks[1]
    left_cheek = landmarks[234]
    right_cheek = landmarks[454]

    nose_x = nose.x * w
    left_x = left_cheek.x * w
    right_x = right_cheek.x * w

    face_width = right_x - left_x
    if face_width <= 0:
        return "CENTER"

    nose_ratio = (nose_x - left_x) / face_width

    if nose_ratio < 0.42:
        return "RIGHT"

    if nose_ratio > 0.58:
        return "LEFT"

    return "CENTER"

def detect_mouth_open(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if not results.multi_face_landmarks:
        return False

    h, w, _ = frame.shape
    landmarks = results.multi_face_landmarks[0].landmark

    upper = landmarks[UPPER_LIP]
    lower = landmarks[LOWER_LIP]

    upper_y = upper.y * h
    lower_y = lower.y * h

    mouth_gap = abs(lower_y - upper_y)

    return mouth_gap > 15

def get_random_challenge():
    return random.choice(["BLINK", "TURN_LEFT", "TURN_RIGHT", "MOUTH_OPEN"])

# def encode_faces():
#     embeddings = []
#     names = []

#     for student_id in os.listdir(DATASET_PATH):
#         folder = os.path.join(DATASET_PATH, student_id)
#         if not os.path.isdir(folder):
#             continue

#         for img_name in os.listdir(folder):
#             img_path = os.path.join(folder, img_name)

#             try:
#                 img = Image.open(img_path).convert("RGB")
#             except:
#                 continue

#             face = mtcnn(img)
#             if face is None:
#                 continue

#             face = face.unsqueeze(0).to(device)

#             with torch.no_grad():
#                 emb = resnet(face).cpu().numpy()[0]

#             embeddings.append(emb)
#             names.append(student_id)

#     np.savez("face_embeddings.npz", embeddings=np.array(embeddings), names=np.array(names))
#     print("✅ Encoding completed: face_embeddings.npz generated")

def encode_faces(new_student_id):
    embeddings = []
    names = []

    if os.path.exists("face_embeddings.npz"):
        data = np.load("face_embeddings.npz", allow_pickle=True)
        embeddings = list(data["embeddings"])
        names = list(data["names"])

    filtered_embeddings = []
    filtered_names = []

    for emb, nm in zip(embeddings, names):
        if nm != new_student_id:
            filtered_embeddings.append(emb)
            filtered_names.append(nm)

    embeddings = filtered_embeddings
    names = filtered_names

    folder = os.path.join(DATASET_PATH, new_student_id)

    if not os.path.exists(folder):
        print("❌ Student folder not found:", folder)
        return

    for img_name in os.listdir(folder):
        img_path = os.path.join(folder, img_name)

        try:
            img = Image.open(img_path).convert("RGB")
        except:
            continue

        face = mtcnn(img)
        if face is None:
            continue

        face = face.unsqueeze(0).to(device)

        with torch.no_grad():
            emb = resnet(face).cpu().numpy()[0]

        embeddings.append(emb)
        names.append(new_student_id)

    np.savez("face_embeddings.npz",
             embeddings=np.array(embeddings),
             names=np.array(names))

    print(f"✅ Encoding completed for {new_student_id} (appended to embeddings)")

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def recognize_face(frame, known_embeddings, known_names):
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

def mark_attendance(roll):
    now = datetime.now()
    date = now.strftime("%Y-%m-%d")
    time = now.strftime("%H:%M:%S")

    if (not os.path.exists(ATTENDANCE_FILE)) or os.stat(ATTENDANCE_FILE).st_size == 0:
        df = pd.DataFrame(columns=["Roll", "Date", "Time", "Status"])
        df.to_csv(ATTENDANCE_FILE, index=False)

    df = pd.read_csv(ATTENDANCE_FILE)

    df["Roll"] = df["Roll"].astype(str).str.strip()
    df["Date"] = df["Date"].astype(str).str.strip()

    roll = str(roll).strip()
    date = str(date).strip()

    already_marked = df[(df["Roll"] == roll) & (df["Date"] == date)].shape[0] > 0

    if already_marked:
        return False

    new_row = {
        "Roll": roll,
        "Date": date,
        "Time": time,
        "Status": "Present"
    }

    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    df.to_csv(ATTENDANCE_FILE, index=False)

    return True

class SmartAttendancePortal:
    def __init__(self, root):
        self.root = root
        self.root.title("Smart Attendance Portal")
        self.root.geometry("850x650")
        self.root.resizable(False, False)
        self.root.configure(bg="#0f172a")

        self.current_frame = None
        self.cap = None
        self.capture_count = 0
        self.roll_no = None
        self.running_capture = False

        self.show_home()

    def show_home(self):
        self.clear_window()

        main = tk.Frame(self.root, bg="#0f172a")
        main.pack(fill="both", expand=True)

        tk.Label(main, text="Smart Attendance Portal",
                 font=("Segoe UI", 22, "bold"),
                 bg="#0f172a", fg="white").pack(pady=20)

        tk.Label(main, text="Face + Voice + 2-Step Random Liveness Challenge",
                 font=("Segoe UI", 12),
                 bg="#0f172a", fg="#38bdf8").pack(pady=5)

        tk.Button(main, text="Register Student",
                  font=("Segoe UI", 14, "bold"),
                  bg="#22c55e", fg="white",
                  width=22, command=self.show_register).pack(pady=15)

        tk.Button(main, text="Start Attendance",
                  font=("Segoe UI", 14, "bold"),
                  bg="#3b82f6", fg="white",
                  width=22, command=self.start_attendance_ui).pack(pady=10)

        tk.Button(main, text="Exit",
                  font=("Segoe UI", 14, "bold"),
                  bg="#ef4444", fg="white",
                  width=22, command=self.exit_app).pack(pady=20)

    def show_register(self):
        self.clear_window()

        tk.Label(self.root, text="Student Registration",
                 font=("Segoe UI", 20, "bold"),
                 bg="#0f172a", fg="white").pack(pady=10)

        input_frame = tk.Frame(self.root, bg="#0f172a")
        input_frame.pack(pady=5)

        tk.Label(input_frame, text="Roll Number:",
                 font=("Segoe UI", 13),
                 bg="#0f172a", fg="white").grid(row=0, column=0, padx=10)

        self.roll_entry = tk.Entry(input_frame, font=("Segoe UI", 13), width=18)
        self.roll_entry.grid(row=0, column=1)

        self.video_label = tk.Label(self.root, bg="#0f172a")
        self.video_label.pack(pady=10)

        self.status_label = tk.Label(self.root,
                                     text="Status: Enter roll number and click Start Capture",
                                     font=("Segoe UI", 11),
                                     bg="#0f172a", fg="#38bdf8")
        self.status_label.pack(pady=4)

        self.count_label = tk.Label(self.root,
                                    text=f"Captured: 0 / {CAPTURE_LIMIT}",
                                    font=("Segoe UI", 11, "bold"),
                                    bg="#0f172a", fg="white")
        self.count_label.pack(pady=4)

        button_frame = tk.Frame(self.root, bg="#0f172a")
        button_frame.pack(pady=10)

        self.start_capture_btn = tk.Button(button_frame, text="Start Capture",
                                           font=("Segoe UI", 12, "bold"),
                                           bg="#22c55e", fg="white",
                                           width=18, command=self.start_auto_capture)
        self.start_capture_btn.grid(row=0, column=0, padx=10, pady=5)

        self.submit_btn = tk.Button(button_frame, text="Submit",
                                    font=("Segoe UI", 12, "bold"),
                                    bg="#3b82f6", fg="white",
                                    width=18, state="disabled",
                                    command=self.submit_registration)
        self.submit_btn.grid(row=0, column=1, padx=10, pady=5)

        tk.Button(button_frame, text="Back",
                  font=("Segoe UI", 12, "bold"),
                  bg="#f59e0b", fg="white",
                  width=18, command=self.back_to_home_from_register).grid(row=0, column=2, padx=10, pady=5)

        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)

        self.update_camera_frame()

    def back_to_home_from_register(self):
        if self.cap:
            self.cap.release()
            self.cap = None
        self.show_home()

    def update_camera_frame(self):
        if self.cap is None:
            return

        ret, frame = self.cap.read()
        if not ret:
            return

        frame = cv2.flip(frame, 1)
        self.current_frame = frame.copy()

        pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        boxes, _ = mtcnn.detect(pil_img)

        if boxes is not None:
            for box in boxes:
                x1, y1, x2, y2 = [int(v) for v in box]

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    "Face Detected",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

        frame_resized = cv2.resize(frame, (CAM_WIDTH, CAM_HEIGHT))

        rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        imgtk = ImageTk.PhotoImage(image=img)

        self.video_label.imgtk = imgtk
        self.video_label.configure(image=imgtk)

        self.root.after(15, self.update_camera_frame)

    def start_auto_capture(self):
        roll = self.roll_entry.get().strip()

        if roll == "":
            messagebox.showerror("Error", "Please enter roll number first!")
            return

        self.roll_no = roll
        self.capture_count = 0
        self.running_capture = True

        self.submit_btn.config(state="disabled")
        self.start_capture_btn.config(state="disabled")

        student_folder = os.path.join(DATASET_PATH, roll)
        os.makedirs(student_folder, exist_ok=True)

        self.status_label.config(text="Status: Capturing 10 cropped face images...")
        self.auto_capture_loop()

    def auto_capture_loop(self):
        if not self.running_capture:
            return

        if self.capture_count >= CAPTURE_LIMIT:
            self.running_capture = False
            self.status_label.config(text="Status: ✅ Capture completed. Click Submit.")
            self.submit_btn.config(state="normal")
            return

        if self.current_frame is None:
            self.root.after(500, self.auto_capture_loop)
            return

        pil_img = Image.fromarray(cv2.cvtColor(self.current_frame, cv2.COLOR_BGR2RGB))
        boxes, _ = mtcnn.detect(pil_img)

        if boxes is not None:
            x1, y1, x2, y2 = boxes[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            h, w, _ = self.current_frame.shape
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)

            cropped_face = self.current_frame[y1:y2, x1:x2]

            if cropped_face.size > 0:
                cropped_face = cv2.resize(cropped_face, (160, 160))

                student_folder = os.path.join(DATASET_PATH, self.roll_no)
                img_path = os.path.join(student_folder, f"{self.roll_no}_{self.capture_count+1}.jpg")

                cv2.imwrite(img_path, cropped_face)

                self.capture_count += 1
                self.count_label.config(text=f"Captured: {self.capture_count} / {CAPTURE_LIMIT}")
                self.status_label.config(text=f"Captured cropped face {self.capture_count}/{CAPTURE_LIMIT}")

        self.root.after(800, self.auto_capture_loop)

    def submit_registration(self):
        self.submit_btn.config(state="disabled")
        self.status_label.config(text="Status: Encoding faces... Please wait.")

        def encoding_task():
            # encode_faces()
            encode_faces(self.roll_no)
            messagebox.showinfo("Success", f"Student {self.roll_no} registered successfully!")

            if self.cap:
                self.cap.release()
                self.cap = None

            self.show_home()

        threading.Thread(target=encoding_task).start()

    def start_attendance_ui(self):
        self.clear_window()

        if self.cap:
            self.cap.release()

        tk.Label(self.root, text="Attendance System",
                 font=("Segoe UI", 20, "bold"),
                 bg="#0f172a", fg="white").pack(pady=10)

        self.video_label = tk.Label(self.root, bg="#0f172a")
        self.video_label.pack(pady=10)

        self.status_label = tk.Label(self.root,
                                     text="Status: Waiting for student...",
                                     font=("Segoe UI", 11),
                                     bg="#0f172a", fg="#38bdf8")
        self.status_label.pack(pady=5)

        self.detected_label = tk.Label(self.root, text="Detected Roll: -",
                                       font=("Segoe UI", 11, "bold"),
                                       bg="#0f172a", fg="white")
        self.detected_label.pack(pady=3)

        self.score_label = tk.Label(self.root, text="Similarity Score: -",
                                    font=("Segoe UI", 11, "bold"),
                                    bg="#0f172a", fg="white")
        self.score_label.pack(pady=3)

        tk.Button(self.root, text="Back to Home",
                  font=("Segoe UI", 12, "bold"),
                  bg="#f59e0b", fg="white",
                  width=20, command=self.back_to_home_from_attendance).pack(pady=10)

        if not os.path.exists("face_embeddings.npz"):
            messagebox.showerror("Error", "face_embeddings.npz not found. Register student first.")
            self.show_home()
            return

        data = np.load("face_embeddings.npz", allow_pickle=True)
        self.known_embeddings = data["embeddings"]
        self.known_names = data["names"]

        self.marked_today = set()
        self.current_date = datetime.now().strftime("%Y-%m-%d")
        self.cooldown = 0
        self.frame_counter = 0
        self.last_seen_name = None
        self.no_face_counter = 0

        self.blink_counter = 0
        self.eye_closed = False

        self.challenge_list = []
        self.current_challenge_index = 0
        self.challenge_done = False

        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)

        self.update_attendance_frame()

    def back_to_home_from_attendance(self):
        if self.cap:
            self.cap.release()
            self.cap = None
        self.show_home()

    def reset_liveness(self):
        self.blink_counter = 0
        self.eye_closed = False
        self.challenge_list = []
        self.current_challenge_index = 0
        self.challenge_done = False

    def update_attendance_frame(self):
        if self.cap is None:
            return

        ret, frame = self.cap.read()
        if not ret:
            return

        # frame = cv2.flip(frame, 1)
        self.frame_counter += 1

        new_date = datetime.now().strftime("%Y-%m-%d")
        if new_date != self.current_date:
            self.marked_today.clear()
            self.current_date = new_date
            speak("New day detected. Attendance reset.")

        if self.cooldown > 0:
            self.cooldown -= 1

        name, score = None, None

        if self.frame_counter % FRAME_PROCESS_INTERVAL == 0:
            name, score = recognize_face(frame, self.known_embeddings, self.known_names)
            self.last_result = (name, score)
        else:
            if hasattr(self, "last_result"):
                name, score = self.last_result

        if score is not None and score < SIMILARITY_THRESHOLD:
            name = None
            score = None

        if name is None:
            self.no_face_counter += 1
            self.status_label.config(text="Status: No Student Found")
            self.detected_label.config(text="Detected Roll: -")
            self.score_label.config(text="Similarity Score: -")

            cv2.putText(frame, "No Student Found", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            if self.no_face_counter > 20:
                self.last_seen_name = None

            self.reset_liveness()

        else:
            self.no_face_counter = 0
            self.detected_label.config(text=f"Detected Roll: {name}")
            self.score_label.config(text=f"Similarity Score: {score:.2f}")

            cv2.putText(frame, f"Student: {name}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            if len(self.challenge_list) == 0 or self.current_challenge_index >= len(self.challenge_list):
                self.challenge_list = [random.choice(["BLINK", "TURN_LEFT", "TURN_RIGHT"]),"MOUTH_OPEN", ]
                self.current_challenge_index = 0
                self.challenge_done = False
                self.blink_counter = 0
                self.eye_closed = False

            current_challenge = self.challenge_list[self.current_challenge_index]

            cv2.putText(frame,
                        f"Challenge {self.current_challenge_index+1}/{REQUIRED_CHALLENGES}",
                        (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            if current_challenge == "BLINK":
                self.blink_counter, self.eye_closed = detect_blink(frame, self.blink_counter, self.eye_closed)

                cv2.putText(frame, f"Blink {REQUIRED_BLINKS} times", (20, 120),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

                cv2.putText(frame, f"Blinks: {self.blink_counter}/{REQUIRED_BLINKS}", (20, 160),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

                if self.blink_counter >= REQUIRED_BLINKS:
                    self.challenge_done = True

            elif current_challenge == "TURN_LEFT":
                direction = detect_head_turn(frame)

                cv2.putText(frame, "Turn Head LEFT", (20, 120),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

                cv2.putText(frame, f"Detected: {direction}", (20, 160),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

                if direction == "LEFT":
                    self.challenge_done = True

            elif current_challenge == "TURN_RIGHT":
                direction = detect_head_turn(frame)

                cv2.putText(frame, "Turn Head RIGHT", (20, 120),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

                cv2.putText(frame, f"Detected: {direction}", (20, 160),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

                if direction == "RIGHT":
                    self.challenge_done = True

            elif current_challenge == "MOUTH_OPEN":
                opened = detect_mouth_open(frame)

                cv2.putText(frame, "Open Your Mouth", (20, 120),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

                cv2.putText(frame, f"Detected: {'OPEN' if opened else 'CLOSED'}", (20, 160),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

                if opened:
                    self.challenge_done = True

            if self.challenge_done:
                self.challenge_done = False
                self.current_challenge_index += 1
                self.blink_counter = 0
                self.eye_closed = False

                if self.current_challenge_index >= REQUIRED_CHALLENGES:
                    self.status_label.config(text="Liveness Verified ✅")

                    if name != self.last_seen_name:
                        self.last_seen_name = name

                        if name not in self.marked_today and self.cooldown == 0:
                            speak(f"Liveness verified for roll {name}")
                            speak("Please speak your roll number")                           

                            spoken = listen_roll()

                            if spoken:
                                spoken_clean = ''.join(filter(str.isalnum, spoken.lower()))
                                name_clean = ''.join(filter(str.isalnum, str(name).lower()))

                                print("EXPECTED:", name_clean[-3:])
                                print("HEARD:", spoken_clean)

                                if spoken_clean == name_clean[-3:]:
                                    success = mark_attendance(name)

                                    if success:
                                        self.status_label.config(text=f"✅ Attendance Marked: {name}")
                                        speak("Attendance marked successfully")
                                        self.marked_today.add(name)
                                    else:
                                        self.status_label.config(text="⚠ Attendance already marked today")
                                        speak("Attendance already marked today")
                                     
                                else:
                                    self.status_label.config(text="❌ Voice mismatch")
                                    speak("Voice mismatch. Attendance rejected.")

                                    self.cooldown = COOLDOWN_FRAMES
                                    self.last_seen_name = None
                                    self.reset_liveness()    

                            else:
                                self.status_label.config(text="❌ Could not get")
                                speak("Could not get. Try Again")        

                                self.cooldown = COOLDOWN_FRAMES
                                self.last_seen_name = None
                                self.reset_liveness()

                else:
                    self.status_label.config(text="Next Challenge...")

            else:
                self.status_label.config(text="Liveness Check: Complete the challenge")

        frame_resized = cv2.resize(frame, (CAM_WIDTH, CAM_HEIGHT))
        rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        imgtk = ImageTk.PhotoImage(image=img)

        self.video_label.imgtk = imgtk
        self.video_label.configure(image=imgtk)

        self.root.after(15, self.update_attendance_frame)

    def exit_app(self):
        if self.cap:
            self.cap.release()
        self.root.destroy()

    def clear_window(self):
        for widget in self.root.winfo_children():
            widget.destroy()

if __name__ == "__main__":
    os.makedirs(DATASET_PATH, exist_ok=True)

    root = tk.Tk()
    app = SmartAttendancePortal(root)
    root.mainloop()