Face Recognition Based Attendance System
Overview
This project is a web-based attendance system that uses facial recognition to mark attendance automatically. Built with Flask, OpenCV, and scikit-learn, it captures face images via a webcam, trains a K-Nearest Neighbors (KNN) model for recognition, and logs attendance in CSV files. The front-end is designed with Bootstrap 5 for a responsive and professional user interface, featuring video streaming for real-time face detection and user management.
The system allows users to:

Register new users by capturing face images.
Mark attendance by recognizing faces through a webcam.
View attendance records for the current day.
Manage a database of users stored as face images.

Features

Face Detection: Uses OpenCV's Haar Cascade Classifier (haarcascade_frontalface_default.xml) to detect faces in real-time.
Face Recognition: Employs a KNN model to identify registered users based on face images.
Attendance Logging: Records attendance in daily CSV files (Attendance/Attendance-MM_DD_YY.csv) with name, ID, and timestamp.
Web Interface:
Displays today's attendance records in a table.
Allows adding new users with a form and live video feed.
Streams video for attendance marking and user registration.


Responsive Design: Built with Bootstrap 5 for mobile-friendly and accessible UI.
Client-Side Validation: Ensures valid user inputs (e.g., username and ID) using JavaScript.
Error Handling: Robust handling of file operations, webcam access, and model training.

Prerequisites

Python 3.8+
Webcam (for capturing face images)
Internet connection (for CDN-hosted Bootstrap and Material Icons)
Dependencies (listed in Dependencies)

Installation

Clone the Repository:
git clone <repository-url>
cd face-recognition-attendance-system


Set Up a Virtual Environment (recommended):
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate


Install Dependencies:
pip install flask opencv-python numpy scikit-learn pandas joblib


Download Haar Cascade File:

Download haarcascade_frontalface_default.xml from OpenCV's GitHub.
Place it in the project root directory.


Create a Background Image:

Create or download a background.png image (used as a placeholder in the original code).
Place it in the project root directory. (Note: The current implementation does not use this image, but it’s required for compatibility with the original code.)


Directory Structure:Ensure the following structure is created automatically or manually:
project/
├── static/
│   ├── css/
│   │   └── styles.css
│   ├── faces/
├── templates/
│   ├── home.html
│   ├── add.html
├── Attendance/
├── background.png
├── haarcascade_frontalface_default.xml
├── app.py
├── README.md



Usage

Run the Application:
python app.py

The Flask server will start at http://localhost:5000.

Access the Web Interface:

Open a browser and navigate to http://localhost:5000.
The home page displays:
Today's attendance records in a table.
A button to start the attendance video stream.
A form to add new users.
The total number of registered users.




Mark Attendance:

Click "Start Attendance" to begin the video stream.
The system detects faces, identifies registered users, and logs their attendance in the daily CSV file.
The video stream shows a bounding box and user name for recognized faces.


Add a New User:

Enter a username (letters and spaces only) and user ID (positive number) in the form.
Click "Add New User" to navigate to the capture page.
The system captures 10 face images via the webcam and trains the KNN model.
Return to the home page to view updated user count and attendance.


View Attendance:

Attendance records are displayed in a table with columns for serial number, name, ID, and time.
Records are stored in Attendance/Attendance-MM_DD_YY.csv.



File Structure

app.py: The main Flask application with routes for home, attendance, and user addition. Handles face detection, recognition, and attendance logging.
templates/home.html: Displays the main interface with attendance records, a video stream toggle, and a form to add users.
templates/add.html: Shows a video stream for capturing face images when adding a new user.
static/css/styles.css: Custom CSS for styling the interface, ensuring responsiveness and consistency.
static/faces/: Stores face images for each user in subdirectories named <username>_<userid>.
Attendance/: Stores daily attendance CSV files.
haarcascade_frontalface_default.xml: OpenCV Haar Cascade for face detection.
background.png: Placeholder image (not used in the current implementation but required for compatibility).

Dependencies

flask: Web framework for the backend.
opencv-python: For face detection and webcam handling.
numpy: For array operations in face recognition.
scikit-learn: For the KNN model.
pandas: For CSV file handling.
joblib: For saving and loading the KNN model.
bootstrap (v5.3.3, CDN): For responsive front-end design.
google-material-icons (CDN): For icons in the interface.

Install Python dependencies:
pip install flask opencv-python numpy scikit-learn pandas joblib

Routes

/: Home page displaying attendance records, user count, and a form to add new users.
/start: Streams video for real-time face recognition and attendance marking.
/add: Handles GET (displays form) and POST (captures face images and trains the model).
/add_stream: Streams video for capturing face images during user addition.

Technical Details

Face Detection: Uses haarcascade_frontalface_default.xml to detect faces in webcam frames.
Face Recognition: Trains a KNN model (static/face_recognition_model.pkl) on 50x50 pixel face images stored in static/faces/.
Attendance Storage: Logs entries in Attendance/Attendance-MM_DD_YY.csv with columns Name, Roll, and Time.
Video Streaming: Uses multipart/x-mixed-replace MIME type to stream webcam frames to the browser.
Input Validation:
Client-side: JavaScript ensures usernames contain only letters/spaces and IDs are positive numbers.
Server-side: Sanitizes inputs to prevent invalid filenames or directory traversal.



Known Limitations

Concurrency: The CSV-based attendance storage is not suitable for concurrent access in a production environment. Consider using a database (e.g., SQLite, PostgreSQL) for scalability.
Performance: The KNN model may be slow with many users. Advanced libraries like face_recognition or deep learning models could improve accuracy and speed.
Security: Lacks authentication and CSRF protection. Add these for production use.
Video Streaming: The multipart/x-mixed-replace streaming may lag on low-bandwidth networks. WebRTC or a dedicated streaming server could improve performance.

Deployment
For production:

Use a WSGI server like Gunicorn:pip install gunicorn
gunicorn -w 4 app:app


Disable debug=True in app.py.
Use a reverse proxy (e.g., Nginx) for serving static files and handling HTTPS.
Replace CSV storage with a database.
Add authentication (e.g., Flask-Login) and CSRF protection (e.g., Flask-WTF).
Optimize video streaming (e.g., reduce frame size or quality).

Troubleshooting

Webcam Issues: Ensure the webcam is accessible (cv2.VideoCapture(0)). Check device permissions or try a different index (e.g., 1).
Model Not Found: If /start shows "No trained model found," add a new user via /add to train the model.
Haar Cascade Errors: Verify that haarcascade_frontalface_default.xml is in the project root and readable.
Video Stream Not Displaying: Ensure the browser supports multipart/x-mixed-replace (modern browsers like Chrome, Firefox, Edge are compatible).

Contributing
Contributions are welcome! To contribute:

Fork the repository.
Create a feature branch (git checkout -b feature-name).
Commit changes (git commit -m "Add feature").
Push to the branch (git push origin feature-name).
Open a pull request.

Please include tests and update documentation for new features.
License
This project is licensed under the MIT License. See the LICENSE file for details.
Acknowledgments

Built with Flask, OpenCV, and Bootstrap.
Haar Cascade Classifier from OpenCV’s official repository.
Inspired by real-world attendance automation needs.
# FACE_RECOGNITION_ATTENDANCE_SYSTEM.
# FACE_RECOGNITION_ATTENDANCE_SYSTEM.
# FACE_RECOGNITION_ATTENDANCE_SYSTEM.
# FACE_RECOGNITION_ATTENDANCE_SYSTEM.
# FACE_RECOGNITION_ATTENDANCE_SYSTEM.
