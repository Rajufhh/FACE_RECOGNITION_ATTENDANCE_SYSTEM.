import cv2
import os
from flask import Flask, request, render_template, Response
from datetime import date, datetime
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
import pandas as pd
import joblib
from pathlib import Path
import re

app = Flask(__name__)

# Configuration
N_IMAGES = 10  # Number of images to capture for each user
BASE_DIR = Path(__file__).parent
STATIC_DIR = BASE_DIR / "static"
FACES_DIR = STATIC_DIR / "faces"
ATTENDANCE_DIR = BASE_DIR / "Attendance"
BACKGROUND_IMAGE_PATH = BASE_DIR / "background.png"
MODEL_PATH = STATIC_DIR / "face_recognition_model.pkl"
CASCADE_PATH = BASE_DIR / "haarcascade_frontalface_default.xml"

# Initialize directories and files
def initialize_system():
    """Create necessary directories and initialize attendance CSV."""
    try:
        for directory in [ATTENDANCE_DIR, STATIC_DIR, FACES_DIR]:
            directory.mkdir(exist_ok=True)
        
        datetoday = date.today().strftime("%m_%d_%y")
        attendance_file = ATTENDANCE_DIR / f"Attendance-{datetoday}.csv"
        if not attendance_file.exists():
            with open(attendance_file, "w") as f:
                f.write("Name,Roll,Time")
    except Exception as e:
        print(f"Error initializing system: {e}")
        raise

# Load face detector
try:
    face_detector = cv2.CascadeClassifier(str(CASCADE_PATH))
    if face_detector.empty():
        raise ValueError("Failed to load Haar cascade classifier")
except Exception as e:
    print(f"Error loading face detector: {e}")
    raise

def total_registered_users():
    """Return the number of registered users."""
    return len([d for d in FACES_DIR.iterdir() if d.is_dir()])

def extract_faces(img):
    """Extract faces from an image using Haar cascade."""
    try:
        if img is None or len(img.shape) < 2:
            return []
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(20, 20))
        return faces
    except Exception as e:
        print(f"Error in face extraction: {e}")
        return []

def identify_face(face_array):
    """Identify a face using the trained KNN model."""
    try:
        model = joblib.load(MODEL_PATH)
        return model.predict(face_array)[0]
    except Exception as e:
        print(f"Error identifying face: {e}")
        return None

def train_model():
    """Train the KNN model with face data."""
    faces = []
    labels = []
    try:
        for user_dir in FACES_DIR.iterdir():
            if not user_dir.is_dir():
                continue
            user = user_dir.name
            for img_path in user_dir.glob("*.jpg"):
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                resized_face = cv2.resize(img, (50, 50))
                faces.append(resized_face.ravel())
                labels.append(user)
        
        if not faces:
            print("No face data found for training")
            return
        
        faces = np.array(faces)
        knn = KNeighborsClassifier(n_neighbors=5)
        knn.fit(faces, labels)
        joblib.dump(knn, MODEL_PATH)
        print("Model training completed")
    except Exception as e:
        print(f"Error training model: {e}")

def extract_attendance():
    """Read attendance data from CSV."""
    datetoday = date.today().strftime("%m_%d_%y")
    attendance_file = ATTENDANCE_DIR / f"Attendance-{datetoday}.csv"
    try:
        df = pd.read_csv(attendance_file)
        return df["Name"], df["Roll"], df["Time"], len(df)
    except FileNotFoundError:
        return [], [], [], 0
    except Exception as e:
        print(f"Error reading attendance: {e}")
        return [], [], [], 0

def add_attendance(name):
    """Add an attendance record to the CSV."""
    try:
        username, userid = name.split("_")
        current_time = datetime.now().strftime("%H:%M:%S")
        datetoday = date.today().strftime("%m_%d_%y")
        attendance_file = ATTENDANCE_DIR / f"Attendance-{datetoday}.csv"
        
        df = pd.read_csv(attendance_file)
        if int(userid) not in df["Roll"].values:
            with open(attendance_file, "a") as f:
                f.write(f"\n{username},{userid},{current_time}")
    except Exception as e:
        print(f"Error adding attendance: {e}")

def get_all_users():
    """Get list of all registered users."""
    try:
        user_dirs = [d for d in FACES_DIR.iterdir() if d.is_dir()]
        names = []
        rolls = []
        for user_dir in user_dirs:
            name, roll = user_dir.name.split("_")
            names.append(name)
            rolls.append(roll)
        return user_dirs, names, rolls, len(user_dirs)
    except Exception as e:
        print(f"Error getting users: {e}")
        return [], [], [], 0

def sanitize_input(text):
    """Sanitize user input to prevent invalid filenames."""
    return re.sub(r"[^\w\s-]", "", text).strip()

@app.route("/")
def home():
    """Render the home page with attendance data."""
    names, rolls, times, length = extract_attendance()
    return render_template(
        "home.html",
        names=names,
        rolls=rolls,
        times=times,
        l=length,
        totalreg=total_registered_users(),
        datetoday2=date.today().strftime("%d-%B-%Y")
    )

def generate_frames():
    """Generate video frames for streaming."""
    try:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Error: Could not open webcam")
            return
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            faces = extract_faces(frame)
            if len(faces) > 0:
                (x, y, w, h) = faces[0]
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
                face = cv2.resize(frame[y:y+h, x:x+w], (50, 50))
                identified_person = identify_face(face.reshape(1, -1))
                if identified_person:
                    add_attendance(identified_person)
                    cv2.putText(
                        frame, f"{identified_person}", (x, y-15),
                        cv2.FONT_HERSHEY_COMPLEX, 1, (255, 255, 255), 1
                    )
            
            ret, buffer = cv2.imencode(".jpg", frame)
            frame = buffer.tobytes()
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
    
    except Exception as e:
        print(f"Error in video stream: {e}")
    finally:
        cap.release()

@app.route("/start")
def start():
    """Start face recognition and stream video."""
    if not MODEL_PATH.exists():
        names, rolls, times, length = extract_attendance()
        return render_template(
            "home.html",
            names=names,
            rolls=rolls,
            times=times,
            l=length,
            totalreg=total_registered_users(),
            datetoday2=date.today().strftime("%d-%B-%Y"),
            mess="No trained model found. Please add a new face."
        )
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/add", methods=["GET", "POST"])
def add():
    """Add a new user and capture face images."""
    if request.method == "GET":
        return render_template("add.html")  # Assumes add.html exists for user input
    
    newusername = sanitize_input(request.form.get("newusername", ""))
    newuserid = sanitize_input(request.form.get("newuserid", ""))
    if not newusername or not newuserid:
        return render_template(
            "add.html",
            mess="Invalid username or user ID"
        )
    
    userimagefolder = FACES_DIR / f"{newusername}_{newuserid}"
    userimagefolder.mkdir(exist_ok=True)
    
    try:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            return render_template(
                "add.html",
                mess="Could not access webcam"
            )
        
        i, j = 0, 0
        while i < N_IMAGES:
            ret, frame = cap.read()
            if not ret:
                break
            
            faces = extract_faces(frame)
            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 20), 2)
                if j % 5 == 0:
                    img_name = f"{newusername}_{i}.jpg"
                    cv2.imwrite(str(userimagefolder / img_name), frame[y:y+h, x:x+w])
                    i += 1
                j += 1
            
            ret, buffer = cv2.imencode(".jpg", frame)
            frame = buffer.tobytes()
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
        
        train_model()
    except Exception as e:
        print(f"Error adding user: {e}")
    finally:
        cap.release()
    
    names, rolls, times, length = extract_attendance()
    return render_template(
        "home.html",
        names=names,
        rolls=rolls,
        times=times,
        l=length,
        totalreg=total_registered_users(),
        datetoday2=date.today().strftime("%d-%B-%Y")
    )

@app.route("/add_stream")
def add_stream():
    """Stream video for adding a new user."""
    return Response(add(), mimetype="multipart/x-mixed-replace; boundary=frame")

if __name__ == "__main__":
    initialize_system()
    app.run(debug=True, host="0.0.0.0", port=5000)