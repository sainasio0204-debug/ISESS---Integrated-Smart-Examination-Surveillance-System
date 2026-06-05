"""
Face recognition module for ISESS - detects and identifies faces from enrolled student embeddings.
Loads all .pkl embeddings and performs real-time face recognition against the known database.
"""
import os
import logging
from typing import Optional
import cv2
import numpy as np
import face_recognition

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import EMBEDDINGS_DIR, MIN_FACE_SIZE

logger = logging.getLogger(__name__)


class FaceRecognizer:
    """
    Face recognizer that loads student embeddings and performs real-time face identification.
    Maintains internal lists of known encodings, roll numbers, and names for matching.
    """

    def __init__(self):
        """Initialize the recognizer by loading all .pkl embeddings from EMBEDDINGS_DIR."""
        self.known_encodings: list[np.ndarray] = []
        self.known_roll_nos: list[str] = []
        self.known_names: list[str] = []

        self._load_embeddings()

    def _load_embeddings(self) -> None:
        """Load all .pkl embedding files from the embeddings directory."""
        import pickle

        if not os.path.exists(EMBEDDINGS_DIR):
            logger.warning("Embeddings directory not found: %s", EMBEDDINGS_DIR)
            os.makedirs(EMBEDDINGS_DIR, exist_ok=True)
            return

        pkl_files = [f for f in os.listdir(EMBEDDINGS_DIR) if f.endswith('.pkl')]

        for pkl_file in pkl_files:
            try:
                with open(os.path.join(EMBEDDINGS_DIR, pkl_file), 'rb') as f:
                    data = pickle.load(f)

                if isinstance(data, dict) and 'roll_no' in data and 'encoding' in data:
                    self.known_encodings.append(np.array(data['encoding']))
                    self.known_roll_nos.append(data['roll_no'])
                    self.known_names.append(data.get('name', 'Unknown'))
                    logger.debug("Loaded embedding for %s (%s)",
                                data.get('name', 'Unknown'), data['roll_no'])
            except Exception as e:
                logger.warning("Failed to load embedding file %s: %s", pkl_file, e)

        logger.info("Loaded %d student embeddings", len(self.known_encodings))

    def recognize(self, frame: np.ndarray) -> list[dict]:
        """
        Detect and recognize all faces in a frame.

        Args:
            frame: BGR image as numpy array

        Returns:
            List of dicts with roll_no, name, confidence, and bbox for each detected face
        """
        if len(self.known_encodings) == 0:
            logger.warning("No known embeddings loaded - all faces will be UNKNOWN")

        # Ensure frame is 8-bit, then convert BGR/BGRA/Gray to RGB
        if frame.dtype != np.uint8:
            frame = frame.astype(np.uint8)
        if len(frame.shape) == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
        elif frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2RGB)
        else:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Resize to 640px wide for detection — much faster on CPU
        # Bounding boxes are scaled back to original resolution afterwards
        PROCESS_WIDTH = 640
        orig_h, orig_w = frame.shape[:2]
        scale = PROCESS_WIDTH / orig_w
        small_frame = cv2.resize(frame, (PROCESS_WIDTH, int(orig_h * scale)))

        # Detect faces on the small frame
        face_locations_small = face_recognition.face_locations(small_frame, model="hog")

        # Scale bounding boxes back to original resolution
        face_locations = [
            (int(top / scale), int(right / scale),
             int(bottom / scale), int(left / scale))
            for (top, right, bottom, left) in face_locations_small
        ]

        results = []

        for (top, right, bottom, left) in face_locations:
            # Filter out small faces
            face_height = bottom - top
            face_width = right - left

            if face_height < MIN_FACE_SIZE or face_width < MIN_FACE_SIZE:
                continue

            # Compute encoding on full resolution frame for better accuracy
            face_encoding = face_recognition.face_encodings(
                frame, [(top, right, bottom, left)]
            )
            
            if not face_encoding:
                continue
            
            face_encoding = face_encoding[0]
            
            # Match against known encodings
            roll_no = "UNKNOWN"
            name = "Unknown"
            confidence = 0.0
            
            if len(self.known_encodings) > 0:
                # Compute face distances
                face_distances = face_recognition.face_distance(
                    self.known_encodings, face_encoding
                )
                
                if len(face_distances) > 0:
                    best_match_index = int(np.argmin(face_distances))
                    min_distance = face_distances[best_match_index]
                    
                    # Confidence is 1 - distance (higher is better)
                    confidence = float(1 - min_distance)
                    
                    # Check if match is good enough (threshold from config)
                    if confidence >= 0.5:  # Basic threshold
                        roll_no = self.known_roll_nos[best_match_index]
                        name = self.known_names[best_match_index]
            
            results.append({
                "roll_no": roll_no,
                "name": name,
                "confidence": confidence,
                "bbox": (top, right, bottom, left)
            })
        
        return results