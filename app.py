from flask import Flask, request, render_template, redirect, url_for, Response
from datetime import date, datetime
from sklearn.neighbors import KNeighborsClassifier
import cv2
import os
import numpy as np
import pandas as pd
import joblib
import pywhatkit as kit
import threading

app = Flask(__name__)
print("http://localhost:5000/")

# -------------------------
# Configuration / Globals
# -------------------------
nimgs = 10
datetoday = date.today().strftime("%m_%d_%y")
datetoday2 = date.today().strftime("%d-%B-%Y")
MODEL_PATH = 'static/face_recognition_model.pkl'

face_detector = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

os.makedirs("Attendance", exist_ok=True)
os.makedirs("static/faces", exist_ok=True)

# Create today's attendance file header if missing
attendance_path = f'Attendance/Attendance-{datetoday}.csv'
if not os.path.exists(attendance_path):
    with open(attendance_path, 'w') as f:
        f.write('Name,Roll,WhatsApp,Time,Accuracy,Percentage\n')

# Create users.csv if missing
if not os.path.exists("users.csv"):
    with open("users.csv", "w") as f:
        f.write("Name,Roll,WhatsApp\n")

# -------------------------
# Utility functions
# -------------------------

def normalize_whatsapp(number: str) -> str | None:
    """Return digits only (without +) or None if invalid."""
    if number is None:
        return None
    s = str(number).strip()
    s = s.replace('+', '').replace(' ', '').replace('-', '').replace('(', '').replace(')', '')
    if s.isdigit():
        return s
    return None

def get_user_whatsapp(roll):
    """Return normalized WhatsApp number or None."""
    try:
        df = pd.read_csv("users.csv")
        row = df[df["Roll"].astype(str) == str(roll)]
        if not row.empty:
            return normalize_whatsapp(str(row.iloc[0]["WhatsApp"]))
    except Exception:
        return None
    return None

def extract_faces(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, 1.2, 5, minSize=(20, 20))
    return faces

def load_model_safe():
    if os.path.exists(MODEL_PATH):
        try:
            return joblib.load(MODEL_PATH)
        except Exception as e:
            print("Error loading model:", e)
    return None

def identify_face(facearray):
    model = load_model_safe()
    if model is None:
        return None, 0.0
    try:
        proba = model.predict_proba(facearray)[0]
        pred = model.predict(facearray)[0]
        accuracy = float(np.max(proba) * 100)
        return pred, round(accuracy, 2)
    except Exception as e:
        print("Recognition error:", e)
        return None, 0.0

def train_model():
    faces, labels = [], []
    userlist = os.listdir('static/faces')
    for user in userlist:
        user_folder = f'static/faces/{user}'
        for imgname in os.listdir(user_folder):
            img_path = os.path.join(user_folder, imgname)
            img = cv2.imread(img_path)
            if img is not None:
                try:
                    img = cv2.resize(img, (50, 50)).flatten()
                    faces.append(img)
                    labels.append(user)
                except Exception:
                    continue
    if faces and labels:
        faces = np.array(faces)
        knn = KNeighborsClassifier(n_neighbors=5, weights='distance')
        knn.fit(faces, labels)
        joblib.dump(knn, MODEL_PATH)
        print("Model trained and saved.")
    else:
        print("No faces found to train.")

def calculate_percentage_for_roll(roll):
    try:
        df_all = pd.read_csv(attendance_path)
    except Exception:
        return 0.0
    total_entries = df_all.shape[0]
    if total_entries == 0:
        return 0.0
    user_entries = df_all[df_all["Roll"].astype(str) == str(roll)].shape[0]
    return round((user_entries / total_entries) * 100, 2)

def append_attendance_row(username, userid, whatsapp, current_time, accuracy, percentage):
    with open(attendance_path, 'a') as f:
        f.write(f'{username},{userid},{whatsapp or ""},{current_time},{accuracy},{percentage}\n')

def send_whatsapp_async(to_number_digits, message):
    def _worker(number, msg):
        try:
            if not number:
                print("No WhatsApp number provided; skipping message.")
                return
            target = f"+{number}"
            kit.sendwhatmsg_instantly(target, msg, wait_time=10, tab_close=True, close_time=3)
            print("WhatsApp sent to", target)
        except Exception as e:
            print("Failed to send WhatsApp:", e)
    t = threading.Thread(target=_worker, args=(to_number_digits, message), daemon=True)
    t.start()

def add_attendance(name_label, accuracy):
    if not name_label:
        return
    try:
        username, userid = name_label.split('_', 1)
    except Exception:
        print("Invalid label format:", name_label)
        return
    try:
        df = pd.read_csv(attendance_path)
    except Exception:
        with open(attendance_path, 'w') as f:
            f.write('Name,Roll,WhatsApp,Time,Accuracy,Percentage\n')
        df = pd.read_csv(attendance_path)

    if str(userid) in df['Roll'].astype(str).values:
        return

    current_time = datetime.now().strftime("%H:%M:%S")
    whatsapp_digits = get_user_whatsapp(userid)
    percentage = calculate_percentage_for_roll(userid)

    append_attendance_row(username, userid, whatsapp_digits, current_time, accuracy, percentage)

    if whatsapp_digits:
        msg = f"Hello {username}, your attendance is marked ✅ at {current_time}. Current %: {percentage}"
        send_whatsapp_async(whatsapp_digits, msg)

# -------------------------
# Routes
# -------------------------

@app.route('/')
def home():
    try:
        df = pd.read_csv(attendance_path)
        records = df.to_dict(orient='records')
    except Exception:
        records = []
    total_reg = len(os.listdir('static/faces'))
    return render_template('home.html', names=[r.get('Name') for r in records],
                           rolls=[r.get('Roll') for r in records],
                           times=[r.get('Time') for r in records],
                           l=len(records), totalreg=total_reg, datetoday2=datetoday2)

@app.route('/add', methods=['POST'])
def add():
    newusername = request.form.get('newusername', '').strip()
    newuserid = request.form.get('newuserid', '').strip()
    whatsapp = request.form.get('whatsapp', '').strip()

    if not (newusername and newuserid):
        return "Missing Name or Roll number!", 400

    # Normalize WhatsApp (digits only)
    w_digits = ''.join(filter(str.isdigit, whatsapp)) if whatsapp else ''

    # Load or create CSV
    if os.path.exists("users.csv"):
        df_users = pd.read_csv("users.csv", dtype=str).fillna('')
    else:
        df_users = pd.DataFrame(columns=["Name", "Roll", "WhatsApp"])

    # Clean CSV values
    df_users['Name'] = df_users['Name'].str.strip().str.lower()
    df_users['Roll'] = df_users['Roll'].str.strip()
    df_users['WhatsApp'] = df_users['WhatsApp'].str.strip()

    # Clean input values
    newusername_clean = newusername.lower()
    newuserid_clean = newuserid

    # Check duplicates individually
    if (df_users['Name'] == newusername_clean).any():
        return "Duplicate Name found!", 400
    if (df_users['Roll'] == newuserid_clean).any():
        return "Duplicate Roll number found!", 400
    if w_digits and (df_users['WhatsApp'] == w_digits).any():
        return "Duplicate WhatsApp number found!", 400

    # Append new user using pd.concat (instead of deprecated append)
    new_row = pd.DataFrame([{"Name": newusername, "Roll": newuserid, "WhatsApp": w_digits}])
    df_users = pd.concat([df_users, new_row], ignore_index=True)
    df_users.to_csv("users.csv", index=False)

    # Create folder and capture images
    user_folder = f'static/faces/{newusername}_{newuserid}'
    os.makedirs(user_folder, exist_ok=True)

    i, j = 0, 0
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        return "Camera not accessible", 500

    while i < nimgs:
        ret, frame = cap.read()
        if not ret:
            break
        faces = extract_faces(frame)
        for (x, y, w, h) in faces:
            if j % 5 == 0:
                cv2.imwrite(os.path.join(user_folder, f'{newusername}_{i}.jpg'), frame[y:y+h, x:x+w])
                i += 1
            j += 1
        if cv2.waitKey(1) == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

    train_model()

    # Send WhatsApp message to new user
    if w_digits:
        msg = f"Hello {newusername}, your account is registered successfully."
        send_whatsapp_async(w_digits, msg)

    return redirect(url_for('home'))


@app.route('/start')
def start():
    if not os.path.exists(MODEL_PATH):
        try:
            df = pd.read_csv(attendance_path)
            records = df.to_dict(orient='records')
        except Exception:
            records = []
        total_reg = len(os.listdir('static/faces'))
        return render_template('home.html', names=[r.get('Name') for r in records],
                               rolls=[r.get('Roll') for r in records],
                               times=[r.get('Time') for r in records],
                               l=len(records), totalreg=total_reg, datetoday2=datetoday2,
                               mess="No trained model found. Please add a new face.")
    return render_template('camera.html')

@app.route('/video_feed')
def video_feed():
    def gen():
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            print("Camera not accessible")
            return

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            faces = extract_faces(frame)
            if len(faces) > 0:
                x, y, w, h = faces[0]
                cv2.rectangle(frame, (x, y), (x + w, y + h), (86, 32, 251), 2)
                try:
                    crop = cv2.resize(frame[y:y+h, x:x+w], (50, 50)).flatten().reshape(1, -1)
                    person, accuracy = identify_face(crop)
                except Exception:
                    person, accuracy = None, 0.0
                if person:
                    add_attendance(person, accuracy)
                    cv2.putText(frame, f"{person} ({accuracy:.2f}%)", (x, y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

            ret2, buffer = cv2.imencode('.jpg', frame)
            if not ret2:
                continue
            yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

        cap.release()
        cv2.destroyAllWindows()

    return Response(gen(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/reports')
def reports():
    try:
        df = pd.read_csv(attendance_path)
        records = df.to_dict(orient="records")
    except Exception:
        records = []
    return render_template("reports.html", records=records, today=datetoday2)

# -------------------------
# Run
# -------------------------
if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
