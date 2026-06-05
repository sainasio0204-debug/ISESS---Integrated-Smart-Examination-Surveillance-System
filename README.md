Here's a clean, professional, and well-structured **README.md** for your ISESS project:

```markdown
# ISESS - Integrated Smart Examination Surveillance System

**ISESS** is an intelligent, real-time AI-powered examination monitoring and attendance system designed to enhance fairness, security, and efficiency in both physical and hybrid examination environments.

Built with a modular architecture, ISESS combines computer vision, deep learning, and behavioral analysis to automate attendance marking and detect suspicious activities during exams.

---

## ✨ Key Features

### Environment A - Attendance System (Door)
- Real-time face recognition using `face_recognition`
- Liveness detection via Eye Aspect Ratio (EAR) blink analysis
- Deepfake & photo spoof detection using LBP + SVM
- Automatic seat assignment
- Voice feedback for students
- Anti-duplication with cooldowns

### Environment B - Monitoring System (Exam Hall)
- YOLOv8-based object detection (phones, laptops)
- Custom suspicious paper (chit) detection
- MediaPipe-based head pose estimation
  - Short head turns
  - Sustained head turns (copying)
  - Repeated turn patterns
- Intelligent incident scoring with behavior pattern detection
- Real-time ring buffer video clip saving (5s pre + post incident)
- Live invigilator dashboard with Socket.IO

### Additional Capabilities
- Interactive seat zone calibration
- Student enrollment with multi-pose face capture
- Firebase & SendGrid alerts for high-severity incidents
- Comprehensive research metrics & visualization generator
- Fake data generator for testing and research

---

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
