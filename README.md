# 🎓 ISESS – Integrated Smart Examination Surveillance System

## Overview

**ISESS (Integrated Smart Examination Surveillance System)** is an AI-powered examination monitoring and attendance management platform designed to improve fairness, security, and operational efficiency in physical and hybrid examination environments.

The system integrates **Computer Vision**, **Deep Learning**, **Face Recognition**, **Behavior Analysis**, and **Real-Time Monitoring** to automate student attendance, detect suspicious activities, and assist invigilators with intelligent decision-making.

---

## 🚀 Key Features

### 📍 Environment A – Smart Attendance System

A secure entry-point attendance system deployed at the examination hall entrance.

#### Features

* Real-time face recognition using **face_recognition**
* Liveness verification through **Eye Aspect Ratio (EAR)** blink detection
* Deepfake and photo spoof detection using **LBP + SVM**
* Automated student attendance marking
* Intelligent seat allocation and assignment
* Voice-based feedback and guidance
* Anti-duplication mechanism with cooldown protection

---

### 📍 Environment B – Intelligent Examination Monitoring

A real-time surveillance and behavioral analysis system deployed inside examination halls.

#### Features

* **YOLOv8**-based object detection

  * Mobile phone detection
  * Laptop detection
  * Unauthorized object identification

* Custom examination chit/paper detection

* **MediaPipe** head pose estimation

  * Short head-turn detection
  * Sustained head-turn monitoring
  * Repetitive head movement pattern analysis

* Intelligent behavior scoring engine

* Suspicious activity pattern recognition

* Real-time incident detection and alert generation

---

## 🎥 Incident Recording System

To preserve evidence while minimizing storage requirements:

* Ring buffer architecture
* Saves **5 seconds before** and **5 seconds after** detected incidents
* Automatic incident clip generation
* Timestamped evidence storage

---

## 📊 Live Invigilator Dashboard

Real-time monitoring interface powered by **Socket.IO**.

### Dashboard Features

* Live camera feeds
* Student activity tracking
* Incident notifications
* Suspicion score visualization
* Attendance monitoring
* Real-time examination analytics

---

## 🔔 Alert & Notification System

For high-severity incidents, ISESS supports:

* Firebase Cloud Notifications
* Email alerts using SendGrid
* Real-time dashboard warnings
* Automated evidence attachment

---

## ⚙️ Additional Capabilities

### Student Enrollment Module

* Multi-pose facial image capture
* Dataset generation
* Automatic profile creation

### Seat Zone Calibration

* Interactive examination hall mapping
* Dynamic seat-zone configuration

### Research & Analytics Module

* Performance metrics generation
* Incident statistics visualization
* Behavioral trend analysis
* Automated chart creation

### Testing Framework

* Synthetic student data generation
* Fake attendance simulation
* Research dataset creation

---

## 🏗️ Technology Stack

### Artificial Intelligence

* YOLOv8
* Face Recognition
* MediaPipe
* OpenCV
* Scikit-learn
* LBP Feature Extraction
* SVM Classification

### Backend & Communication

* Python
* Flask
* Socket.IO
* Firebase
* SendGrid

### Data Processing

* NumPy
* Pandas
* Matplotlib

---

## 🎯 Applications

* University Examinations
* Competitive Exams
* Online-Proctored Assessments
* Hybrid Examination Environments
* Academic Integrity Research
* Smart Campus Security Systems

---

## 📈 Impact

ISESS aims to reduce manual invigilation workload, improve examination integrity, automate attendance management, and provide explainable AI-assisted monitoring for modern examination environments.

---

## 📜 License

This project is intended for academic research, educational use, and intelligent examination monitoring applications.


## 🛠️ Tech Stack

- **Backend**: Python 3
- **Computer Vision**: OpenCV, dlib, face_recognition, MediaPipe, Ultralytics YOLOv8
- **Machine Learning**: scikit-learn (SVM), Local Binary Patterns (LBP)
- **Web Dashboard**: Flask + Flask-SocketIO
- **Database**: SQLite
- **Cloud**: Firebase Realtime Database, Cloudinary (optional), SendGrid
- **Others**: pyttsx3 (voice), joblib, numpy, matplotlib

---

## 📁 Project Structure

```bash
ISESS/
├── config.py                    # Central configuration
├── db.py                        # Database operations
├── main_attendance.py           # Environment A - Attendance
├── main_monitoring.py           # Environment B - Monitoring
├── setup_check.py               # Environment verification
├── capture_faces.py             # Student face enrollment
├── enroll_from_images.py        # Bulk enrollment
├── calibrate_seats.py           # Seat zone calibration
├── generate_fake_data.py        # Test data generator
├── generate_results.py          # Research paper metrics & graphs
├── test_camera.py               # Camera testing
├── module_a/                    # Attendance modules
├── module_b/                    # Monitoring modules (object, pose, scoring)
├── module_c/                    # Seat mapping & calibration
├── module_d/                    # Dashboard & alerts
├── data/                        # embeddings, seat zones, assignments
├── Images/                      # Student face images
├── recordings/                  # Saved incident clips
├── models/                      # YOLO, deepfake models
├── results/                     # Generated graphs & reports
└── templates/                   # Dashboard HTML
```

---

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/isess.git
cd isess
```

### 2. Environment Setup
```bash
# Recommended: Use conda
conda create -n isess python=3.10
conda activate isess

# Install dependencies
pip install -r requirements.txt
```

> **Note**: `face-recognition` requires `dlib` and `CMake`. See [setup guide](#setup-notes) below.

### 3. Run Setup Check
```bash
python setup_check.py
```

### 4. Student Enrollment
```bash
# Option A: Capture faces live using phone camera
python capture_faces.py

# Option B: Use existing images
python enroll_from_images.py
```

### 5. Seat Calibration (Required for Monitoring)
```bash
python calibrate_seats.py
```

### 6. Start the System

**Terminal 1 - Attendance (Env A)**
```bash
python main_attendance.py
```

**Terminal 2 - Monitoring (Env B)**
```bash
python main_monitoring.py
```

The web dashboard will be available at: `http://localhost:5000`

---

## 📊 Research & Evaluation

ISESS includes a dedicated research results generator:

```bash
python generate_results.py
```

This automatically generates:
- Comprehensive metrics summary
- 8 publication-ready graphs (confidence distribution, incident timeline, risk scores, confusion matrix, etc.)
- Per-session breakdown
- Classification metrics (Precision, Recall, F1)

Output is saved in the `results/` or `results_real/` folder.

---

## 🧪 Testing & Development

- `test_camera.py` — Test IP camera or webcam
- `test_detection.py` — Test object detection + pose estimation
- `generate_fake_data.py` — Populate database with realistic test data

---

## ⚙️ Configuration

All settings are centralized in `config.py`. Key parameters include:
- Camera URLs (`CAM_01_INDEX`, `CAM_02_URL`)
- Detection thresholds (confidence, EAR, head turn, etc.)
- Calibration duration
- Incident scoring weights
- API keys for Firebase, SendGrid, Cloudinary

Create a `.env` file for sensitive credentials.

---

## 📋 Setup Notes

### Installing `face-recognition`
```bash
conda install -c conda-forge dlib
pip install face-recognition
```

### Camera Setup
- For mobile camera: Use **IP Webcam** app and set `CAM_02_URL` in `.env`
- Seat zones must be calibrated before running monitoring

### Model Files
- `yolov8n.pt` (auto-downloaded by Ultralytics)
- `shape_predictor_68_face_landmarks.dat`
- `deepfake_lbp_svm.pkl` (trainable via `DeepfakeDetector.train()`)

---

## 🎯 Use Cases

- University / College examinations
- Competitive exam centers
- Online + offline hybrid proctoring
- Research in AI-based proctoring systems

---

## 📄 License

This project is developed as part of an academic/research initiative. Feel free to use and modify for educational and research purposes.

---

## 🙌 Acknowledgments

- Built using open-source libraries: OpenCV, MediaPipe, YOLOv8, face_recognition, dlib
- Designed for real-world deployment in examination environments

---

**Made with ❤️ for fair and transparent examinations**
