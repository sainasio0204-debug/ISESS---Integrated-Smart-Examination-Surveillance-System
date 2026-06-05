"""
Deepfake detection module for ISESS - uses Local Binary Patterns (LBP) with SVM classifier.
Detects spoofed faces (photos, videos, deepfakes) presented to the camera during attendance.
"""
import os
import logging
from typing import Tuple, Optional
import numpy as np
import cv2
from skimage.feature import local_binary_pattern
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
import joblib

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    DEEPFAKE_MODEL_PATH, DEEPFAKE_CONFIDENCE_THRESHOLD,
    LBP_RADIUS, LBP_N_POINTS, LBP_METHOD, MODELS_DIR
)

logger = logging.getLogger(__name__)


class DeepfakeDetector:
    """
    Deepfake/spoof detector using LBP features and SVM classifier.
    Gracefully degrades if model file is not present, passing all faces as REAL.
    """
    
    def __init__(self):
        """Initialize the detector, loading pre-trained model if available."""
        self.model: Optional[SVC] = None
        
        # Ensure models directory exists
        os.makedirs(MODELS_DIR, exist_ok=True)
        
        # Try loading model
        if os.path.exists(DEEPFAKE_MODEL_PATH):
            try:
                self.model = joblib.load(DEEPFAKE_MODEL_PATH)
                logger.info("Deepfake model loaded from %s", DEEPFAKE_MODEL_PATH)
            except Exception as e:
                logger.warning("Failed to load deepfake model: %s", e)
                self.model = None
        else:
            logger.warning("Deepfake model not found — all faces will pass as REAL")
    
    def _extract_lbp(self, face_crop: np.ndarray) -> np.ndarray:
        """
        Extract Local Binary Pattern histogram features from a face crop.
        
        Args:
            face_crop: BGR image of a face region
            
        Returns:
            Flattened normalized LBP histogram as feature vector
        """
        # Resize to standard size
        face_resized = cv2.resize(face_crop, (128, 128))
        
        # Convert to grayscale
        if len(face_resized.shape) == 3:
            gray = cv2.cvtColor(face_resized, cv2.COLOR_BGR2GRAY)
        else:
            gray = face_resized
        
        # Apply LBP
        lbp = local_binary_pattern(gray, LBP_N_POINTS, LBP_RADIUS, LBP_METHOD)
        
        # Compute normalized histogram
        hist, _ = np.histogram(lbp.ravel(), bins=256, range=(0, 256))
        hist = hist.astype(np.float32)
        hist /= (hist.sum() + 1e-7)  # Normalize
        
        return hist.flatten()
    
    def train(self, real_dir: str, spoof_dir: str) -> None:
        """
        Train the deepfake detector on real and spoof face images.
        
        Args:
            real_dir: Directory containing real face images
            spoof_dir: Directory containing spoof/deepfake face images
        """
        features = []
        labels = []
        
        # Load real faces (label 0)
        if os.path.exists(real_dir):
            for filename in os.listdir(real_dir):
                if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                    try:
                        img = cv2.imread(os.path.join(real_dir, filename))
                        if img is not None:
                            feat = self._extract_lbp(img)
                            features.append(feat)
                            labels.append(0)  # REAL
                    except Exception as e:
                        logger.warning("Failed to process %s: %s", filename, e)
        
        # Load spoof faces (label 1)
        if os.path.exists(spoof_dir):
            for filename in os.listdir(spoof_dir):
                if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                    try:
                        img = cv2.imread(os.path.join(spoof_dir, filename))
                        if img is not None:
                            feat = self._extract_lbp(img)
                            features.append(feat)
                            labels.append(1)  # SPOOF
                    except Exception as e:
                        logger.warning("Failed to process %s: %s", filename, e)
        
        if len(features) < 10:
            logger.error("Not enough training data (need at least 10 samples)")
            return
        
        X = np.array(features)
        y = np.array(labels)
        
        # Split for validation
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Train SVM classifier
        self.model = SVC(kernel='rbf', probability=True, random_state=42)
        self.model.fit(X_train, y_train)
        
        # Evaluate
        accuracy = self.model.score(X_test, y_test)
        logger.info("Deepfake model trained with accuracy: %.2f%%", accuracy * 100)
        
        # Save model
        joblib.dump(self.model, DEEPFAKE_MODEL_PATH)
        logger.info("Model saved to %s", DEEPFAKE_MODEL_PATH)
    
    def predict(self, face_crop: np.ndarray) -> Tuple[str, float]:
        """
        Predict whether a face crop is real or spoof.
        
        Args:
            face_crop: BGR image of a face region
            
        Returns:
            Tuple of (label: "REAL" or "SPOOF", confidence: float)
        """
        if self.model is None:
            return "REAL", 1.0
        
        try:
            features = self._extract_lbp(face_crop)
            features = features.reshape(1, -1)
            
            proba = self.model.predict_proba(features)[0]
            # proba[0] = REAL, proba[1] = SPOOF
            
            if proba[1] >= DEEPFAKE_CONFIDENCE_THRESHOLD:
                return "SPOOF", float(proba[1])
            else:
                return "REAL", float(proba[0])
                
        except Exception as e:
            logger.warning("Deepfake prediction failed: %s", e)
            return "REAL", 1.0