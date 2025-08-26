# Face Recognition Attendance System

A Flask-based web application for automated **attendance management using face recognition**.  
This system allows you to register users with face images, mark attendance via live camera, and optionally send WhatsApp notifications to users.  

---

## Features

- **User Registration**
  - Add new users with **Name, Roll Number, and WhatsApp number**.
  - Capture **multiple face images** automatically via webcam.
  - Prevent duplicate entries based on **Name, Roll, or WhatsApp**.

- **Face Recognition Attendance**
  - Live camera feed detects faces using **OpenCV Haar Cascades**.
  - Recognizes registered users using a **K-Nearest Neighbors (KNN) model**.
  - Marks attendance automatically in **CSV file per day**.
  - Calculates **attendance percentage** for each user.

- **WhatsApp Notifications**
  - Sends instant WhatsApp messages to users when their attendance is marked (requires local WhatsApp Web login).

- **Reports**
  - View daily attendance records with **Name, Roll, WhatsApp, Time, Accuracy, and Percentage**.

---

## Project Structure

FACE_RECOGNITION_ATTENDANCE_SYSTEM/
│
├── app.py # Main Flask application
├── requirements.txt # Python dependencies
├── users.csv # Registered users data
├── Attendance/ # Daily attendance CSV files
├── static/
│ └── faces/ # Captured face images for training
├── templates/
│ ├── home.html
│ ├── camera.html
│ └── reports.html
├── haarcascade_frontalface_default.xml # Face detection model
└── README.md

yaml
Copy
Edit

---

## Installation

1. **Clone the repository**
```bash
git clone https://github.com/Rajufhh/FACE_RECOGNITION_ATTENDANCE_SYSTEM.git
cd FACE_RECOGNITION_ATTENDANCE_SYSTEM
Create a virtual environment (optional but recommended)

bash
Copy
Edit
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows
Install dependencies

bash
Copy
Edit
pip install -r requirements.txt
Run the Flask app

bash
Copy
Edit
python app.py
Open in browser

arduino
Copy
Edit
http://localhost:5000/
Usage
Register Users

Navigate to the home page.

Fill Name, Roll Number, WhatsApp fields and submit.

Webcam will capture multiple images for recognition.

Start Attendance

Click Start to begin face recognition via live camera.

Attendance will be marked automatically in the CSV file.

View Reports

Go to Reports page to see daily attendance records.

WhatsApp Notifications

If a WhatsApp number is provided, the system sends an instant message when attendance is marked.

Ensure WhatsApp Web is logged in on the same system.

Important Notes
The system requires a local webcam for capturing and recognizing faces.

WhatsApp notifications require local WhatsApp Web login; server deployments may not support it.

Attendance CSV files are stored in Attendance/ folder.

All face images are stored in static/faces/ for model training.

Dependencies
Python 3.10+

Flask

OpenCV

pandas

numpy

scikit-learn

joblib

pywhatkit

Future Enhancements
Deploy face recognition attendance dashboard online while keeping camera capture local.

Add multi-camera support for larger classrooms.

Integrate email notifications for users without WhatsApp.

Improve recognition model with deep learning (FaceNet / Dlib).

Author
Raju Bathini
Project GitHub: https://github.com/Rajufhh/FACE_RECOGNITION_ATTENDANCE_SYSTEM.
