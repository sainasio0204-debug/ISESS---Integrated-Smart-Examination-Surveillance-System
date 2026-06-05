"""
Central configuration module for ISESS - Integrated Smart Examination Surveillance System.
All configurable values are defined here for both Env A (attendance) and Env B (monitoring).
"""
import os
from dotenv import load_dotenv

load_dotenv()

# ── Cameras ──────────────────────────────────────────────────────────────────
CAM_01_INDEX       = os.getenv("CAM_01_URL", "10.20.70.131:8080/video")         # Env A — attendance door camera
CAM_02_URL         = os.getenv("CAM_02_URL", "10.20.70.131:8080/video")         # Env B — exam hall camera
CAM_FALLBACK_INDEX = int(os.getenv("CAM_FALLBACK_INDEX", "0"))  # local webcam fallback
CAM_RETRY_COUNT    = 3
CAM_RETRY_DELAY    = 2.0

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR         = os.path.dirname(os.path.abspath(__file__))
IMAGES_DIR       = os.path.join(BASE_DIR, "Images")
EMBEDDINGS_DIR   = os.path.join(BASE_DIR, "data", "embeddings")
FACES_DIR        = os.path.join(BASE_DIR, "data", "enrolled_faces")
ENCODE_FILE      = os.path.join(BASE_DIR, "EncodeFile.p")
import os

DB_PATH = os.getenv("ISESS_DB", "isess.db")
#DB_PATH = "isess_demo.db"
RECORDINGS_CAM01 = os.path.join(BASE_DIR, "recordings", "cam01")
RECORDINGS_CAM02 = os.path.join(BASE_DIR, "recordings", "cam02")
MODELS_DIR       = os.path.join(BASE_DIR, "models")
SEAT_ZONES_PATH  = os.path.join(BASE_DIR, "data", "seat_zones.json")
SEAT_CSV_PATH    = os.path.join(BASE_DIR, "data", "seat_assignments.csv")
PREDICTOR_PATH   = os.path.join(BASE_DIR, "shape_predictor_68_face_landmarks.dat")

# ── Face recognition ──────────────────────────────────────────────────────────
CONFIDENCE_THRESHOLD = 0.65
MIN_FACE_SIZE        = 80

# ── Liveness — dlib EAR blink detection ──────────────────────────────────────
EAR_THRESHOLD   = 0.25
LIVENESS_BUFFER = 60

# ── Deepfake — LBP + SVM ─────────────────────────────────────────────────────
DEEPFAKE_MODEL_PATH           = os.path.join(MODELS_DIR, "deepfake_lbp_svm.pkl")
DEEPFAKE_CONFIDENCE_THRESHOLD = 0.75
LBP_RADIUS   = 3
LBP_N_POINTS = 24
LBP_METHOD   = "uniform"

# ── YOLO object detection ─────────────────────────────────────────────────────
YOLO_CONFIDENCE = 0.45
YOLO_FRAME_SKIP = 3
YOLO_MODEL_PATH = os.path.join(MODELS_DIR, "yolov8n.pt")

# ── Pose estimation (head turn only — lap look removed) ───────────────────────
POSE_FRAME_SKIP          = 2
HEAD_TURN_RATIO          = 0.75   # nose offset threshold for left/right turn
HEAD_TURN_SUSTAIN        = 2.0    # seconds a turn must be held → HEAD_TURN_LONG
HEAD_TURN_PATTERN_COUNT  = 3      # number of turns in window → HEAD_TURN_PATTERN
HEAD_TURN_PATTERN_WINDOW = 300    # seconds — rolling window for pattern detection

# ── Monitoring calibration ────────────────────────────────────────────────────
# Seconds to observe normal scene after teacher presses SPACE before detection starts
CALIBRATION_SECONDS = 240   # 4 minutes

# ── Incident scoring ──────────────────────────────────────────────────────────
INCIDENT_SCORES = {
    "PHONE_DETECTED":    {"score": 5, "severity": "HIGH"},
    "LAPTOP_DETECTED":   {"score": 5, "severity": "HIGH"},
    "HEAD_TURN_LONG":    {"score": 2, "severity": "MEDIUM"},
    "HEAD_TURN_SHORT":   {"score": 1, "severity": "LOW"},
    "HEAD_TURN_PATTERN": {"score": 4, "severity": "HIGH"},
}
SCORE_HIGH   = 10
SCORE_MEDIUM = 7
SCORE_LOW    = 4

# ── Ring buffer and clip saving ───────────────────────────────────────────────
RING_BUFFER_FRAMES = 150   # 5s at 30fps
CLIP_POST_SECONDS  = 5
VIDEO_FPS          = 30
VIDEO_CODEC        = "mp4v"

# ── Session ───────────────────────────────────────────────────────────────────
LATE_THRESHOLD_MINUTES = 15
UNKNOWN_COOLDOWN       = 60    # seconds between UNKNOWN face logs
GHOST_TIMEOUT          = 600   # seconds before absent student flagged

# ── Dashboard ─────────────────────────────────────────────────────────────────
DASHBOARD_HOST = "0.0.0.0"
DASHBOARD_PORT = 5000
ENV_A_PORT     = 5001

# ── Attendance ────────────────────────────────────────────────────────────────
ATTENDANCE_COOLDOWN = 60   # seconds — prevent duplicate entries

# ── Logging ───────────────────────────────────────────────────────────────────
LOG_FORMAT = "%(asctime)s  %(name)-20s  %(levelname)-8s  %(message)s"
LOG_LEVEL  = "INFO"

# ── Firebase ──────────────────────────────────────────────────────────────────
FIREBASE_DATABASE_URL = os.getenv("FIREBASE_DATABASE_URL", "")
SERVICE_ACCOUNT_KEY   = "serviceAccountKey.json"

# ── Cloudinary ────────────────────────────────────────────────────────────────
CLOUDINARY_CLOUD_NAME = os.getenv("CLOUDINARY_CLOUD_NAME", "")
CLOUDINARY_API_KEY    = os.getenv("CLOUDINARY_API_KEY", "")
CLOUDINARY_API_SECRET = os.getenv("CLOUDINARY_API_SECRET", "")

# ── SendGrid ──────────────────────────────────────────────────────────────────
SENDGRID_API_KEY  = os.getenv("SENDGRID_API_KEY", "")
ALERT_EMAIL_FROM  = os.getenv("ALERT_EMAIL_FROM", "")
ALERT_EMAIL_TO    = os.getenv("ALERT_EMAIL_TO", "")

# ── Alert Manager ─────────────────────────────────────────────────────────────
MAX_ALERT_HISTORY = 500

NOISE_ENABLED = False