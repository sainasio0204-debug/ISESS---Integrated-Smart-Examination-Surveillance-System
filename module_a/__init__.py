"""
Module A - Attendance System for ISESS.
Handles face recognition, liveness detection, deepfake detection, and attendance logging at exam entry.
"""
from .face_recognizer import FaceRecognizer
from .liveness import LivenessDetector
from .deepfake_detector import DeepfakeDetector
from .attendance_engine import AttendanceEngine

__all__ = [
    "FaceRecognizer",
    "LivenessDetector",
    "DeepfakeDetector",
    "AttendanceEngine",
]