"""
Liveness detection module for ISESS - uses dlib facial landmarks to detect eye blinks.
Implements Eye Aspect Ratio (EAR) based blink detection to distinguish real faces from photos/videos.
"""
import os
import logging
from collections import deque
from typing import Tuple
import numpy as np
import cv2
import dlib

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import PREDICTOR_PATH, EAR_THRESHOLD, LIVENESS_BUFFER

logger = logging.getLogger(__name__)


class LivenessDetector:
    """
    Liveness detector using dlib facial landmarks and Eye Aspect Ratio (EAR).
    Detects natural blinks to verify the presence of a real person.
    """
    
    def __init__(self):
        """Initialize the liveness detector with dlib predictor and blink buffer."""
        if not os.path.exists(PREDICTOR_PATH):
            raise FileNotFoundError(
                f"shape_predictor_68_face_landmarks.dat not found at {PREDICTOR_PATH}. "
                "Download from: http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2 "
                "and extract to the project root directory."
            )
        
        self._predictor = dlib.shape_predictor(PREDICTOR_PATH)
        self._detector = dlib.get_frontal_face_detector()
        self._ear_buffer: deque = deque(maxlen=LIVENESS_BUFFER)
        
        logger.info("Liveness detector initialized with EAR threshold %.2f", EAR_THRESHOLD)
    
    def _ear(self, eye_landmarks: list) -> float:
        """
        Compute Eye Aspect Ratio for blink detection.
        
        EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
        
        Args:
            eye_landmarks: List of 6 (x, y) tuples representing eye landmarks
            
        Returns:
            Eye Aspect Ratio as float
        """
        if len(eye_landmarks) < 6:
            return 1.0
        
        # Compute vertical distances
        v1 = np.linalg.norm(np.array(eye_landmarks[1]) - np.array(eye_landmarks[5]))
        v2 = np.linalg.norm(np.array(eye_landmarks[2]) - np.array(eye_landmarks[4]))
        
        # Compute horizontal distance
        h = np.linalg.norm(np.array(eye_landmarks[0]) - np.array(eye_landmarks[3]))
        
        if h == 0:
            return 1.0
        
        return (v1 + v2) / (2.0 * h)
    
    def check(self, frame: np.ndarray, bbox: tuple) -> Tuple[bool, float]:
        """
        Check liveness by detecting blinks in the given face region.
        
        Args:
            frame: BGR image as numpy array
            bbox: Face bounding box as (top, right, bottom, left) from face_recognition
            
        Returns:
            Tuple of (is_live: bool, ear_score: float)
            is_live is True if at least one blink was detected in the buffer
        """
        # Convert bbox to dlib rectangle
        top, right, bottom, left = bbox
        rect = dlib.rectangle(left, top, right, bottom)

        # Safely convert frame to grayscale (handle BGR, BGRA, or already gray)
        if len(frame.shape) == 2:
            gray = frame  # already grayscale
        elif frame.shape[2] == 4:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
        else:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Get facial landmarks
        shape = self._predictor(gray, rect)
        
        # Extract eye landmarks
        # Left eye: points 36-41, Right eye: points 42-47
        left_eye = [(shape.part(i).x, shape.part(i).y) for i in range(36, 42)]
        right_eye = [(shape.part(i).x, shape.part(i).y) for i in range(42, 48)]
        
        # Compute EAR for both eyes
        left_ear = self._ear(left_eye)
        right_ear = self._ear(right_eye)
        
        avg_ear = (left_ear + right_ear) / 2.0
        
        # Add to buffer
        self._ear_buffer.append(avg_ear)
        
        # Check if any value in buffer dropped below threshold (blink detected)
        is_live = any(ear < EAR_THRESHOLD for ear in self._ear_buffer)
        
        # Compute average EAR score from buffer
        ear_score = float(np.mean(self._ear_buffer)) if self._ear_buffer else avg_ear
        
        return is_live, ear_score