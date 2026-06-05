"""
Environment verification script for ISESS - checks all required dependencies and configurations.
Run this before first use to verify the environment is correctly set up.
"""
import os
import sys
import glob
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

# Import config paths
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    PREDICTOR_PATH, SEAT_CSV_PATH, SEAT_ZONES_PATH,
    EMBEDDINGS_DIR, CAM_01_INDEX, CAM_FALLBACK_INDEX
)


def _try_camera(source) -> bool:
    """Attempt to open a camera at the given index or URL."""
    try:
        import cv2
        cap = cv2.VideoCapture(source)
        # Flush a few frames to avoid false black-frame failures on IP streams
        for _ in range(5):
            cap.grab()
        ret, _ = cap.read()
        cap.release()
        return ret
    except Exception:
        return False


def _try_import(module_name: str) -> bool:
    """Attempt to import a module and return success status."""
    try:
        __import__(module_name)
        return True
    except ImportError:
        return False


def run_checks() -> bool:
    """Run all environment checks and return True if all pass."""
    checks = [
        ("shape_predictor_68_face_landmarks.dat", os.path.exists(PREDICTOR_PATH),
         "Download from http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"),

        ("data/seat_assignments.csv", os.path.exists(SEAT_CSV_PATH),
         "Create CSV with columns: roll_no,name,seat_no"),

        ("data/seat_zones.json", os.path.exists(SEAT_ZONES_PATH),
         "Run: python calibrate_seats.py"),

        ("data/embeddings/ (at least 1 student)", len(glob.glob(os.path.join(EMBEDDINGS_DIR, "*.pkl"))) > 0,
         "Run: python enroll_from_images.py"),

        ("CAM-01 accessible", _try_camera(CAM_01_INDEX if CAM_01_INDEX else CAM_FALLBACK_INDEX),
         f"Set IP_CAM_URL in .env (e.g. http://<phone-ip>:8080/videofeed) or check local webcam index {CAM_FALLBACK_INDEX}"),

        ("face_recognition importable", _try_import("face_recognition"),
         "pip install face-recognition (requires dlib and CMake)"),

        ("dlib importable", _try_import("dlib"),
         "conda install -c conda-forge dlib  OR  pip install dlib (requires CMake)"),

        ("ultralytics importable", _try_import("ultralytics"),
         "pip install ultralytics"),

        ("mediapipe importable", _try_import("mediapipe"),
         "pip install mediapipe"),
    ]

    all_passed = True
    print("\n" + "=" * 60)
    print("ISESS Environment Setup Check")
    print("=" * 60 + "\n")

    for name, passed, fix_instruction in checks:
        status = "[PASS]" if passed else "[FAIL]"
        print(f"{status} {name}")
        if not passed:
            print(f"       → Fix: {fix_instruction}")
            all_passed = False

    print("\n" + "=" * 60)
    if all_passed:
        print("All checks passed! Environment is ready.")
        print("=" * 60 + "\n")
        return True
    else:
        print("Some checks failed. Please fix the issues above.")
        print("=" * 60 + "\n")
        return False


if __name__ == "__main__":
    success = run_checks()
    sys.exit(0 if success else 1)