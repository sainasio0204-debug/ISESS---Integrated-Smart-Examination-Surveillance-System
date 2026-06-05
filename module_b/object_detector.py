"""
Object detection module for ISESS - uses YOLOv8 to detect phones, books, and suspicious objects.
Also implements traditional CV-based chit/paper detection with hand proximity analysis.
"""
import os
import sys
import logging
from typing import Optional
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    YOLO_MODEL_PATH, YOLO_CONFIDENCE, YOLO_FRAME_SKIP, MODELS_DIR
)

logger = logging.getLogger(__name__)


class ObjectDetector:
    TARGET_CLASSES = {
        67: "cell phone",
        63: "laptop"
    }

    def __init__(self):
        self._model = None
        self._frame_count = 0
        os.makedirs(MODELS_DIR, exist_ok=True)
        try:
            from ultralytics import YOLO
            self._model = YOLO(YOLO_MODEL_PATH)
            logger.info("YOLO model loaded from %s", YOLO_MODEL_PATH)
        except ImportError:
            logger.warning("Ultralytics not installed - object detection disabled")
        except Exception as e:
            logger.warning("Failed to load YOLO model: %s", e)

    def detect(self, frame: np.ndarray) -> list[dict]:
        results = []
        self._frame_count += 1
        yolo_results = self._detect_yolo(frame)
        results.extend(yolo_results)
        if self._frame_count % YOLO_FRAME_SKIP == 0:
            chit_results = self._detect_chits(frame, yolo_results)
            results.extend(chit_results)
        return results

    def _detect_yolo(self, frame: np.ndarray) -> list[dict]:
        if self._model is None:
            return []
        if self._frame_count % YOLO_FRAME_SKIP != 0:
            return []
        try:
            predictions = self._model.predict(frame, conf=YOLO_CONFIDENCE, verbose=False)
            results = []
            for pred in predictions:
                boxes = pred.boxes
                if boxes is None:
                    continue
                for i in range(len(boxes)):
                    class_id = int(boxes.cls[i].item())
                    if class_id not in self.TARGET_CLASSES:
                        continue
                    class_name = self.TARGET_CLASSES[class_id]
                    confidence = float(boxes.conf[i].item())
                    x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy()
                    bbox = [int(x1), int(y1), int(x2), int(y2)]
                    centre = ((bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2)
                    results.append({
                        "class_name": class_name,
                        "confidence": confidence,
                        "bbox": bbox,
                        "centre": centre
                    })
            return results
        except Exception as e:
            logger.warning("YOLO detection failed: %s", e)
            return []

    '''def _detect_chits(self, frame: np.ndarray, yolo_results: list[dict]) -> list[dict]:
        results = []
        try:
            h, w = frame.shape[:2]
            frame_area = h * w

            MIN_AREA_RATIO = 0.002
            MAX_AREA_RATIO = 0.15
            MIN_SOLIDITY = 0.70

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            blur = cv2.GaussianBlur(gray, (5, 5), 0)
            thresh = cv2.adaptiveThreshold(
                blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV, 31, 6
            )
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
            thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
            contours, _ = cv2.findContours(
                thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

            yolo_bboxes = [d['bbox'] for d in yolo_results]

            for contour in contours:
                area = cv2.contourArea(contour)
                area_ratio = area / frame_area
                if area_ratio < MIN_AREA_RATIO or area_ratio > MAX_AREA_RATIO:
                    continue
                hull = cv2.convexHull(contour)
                hull_area = cv2.contourArea(hull)
                solidity = area / (hull_area + 1e-7)
                if solidity < MIN_SOLIDITY:
                    continue
                x, y, cw, ch = cv2.boundingRect(contour)
                aspect_ratio = cw / (ch + 1e-7)
                if not (1.5 <= aspect_ratio <= 6.0):
                    continue
                bbox_center = (x + cw // 2, y + ch // 2)
                overlaps_yolo = False
                for bx1, by1, bx2, by2 in yolo_bboxes:
                    if bx1 <= bbox_center[0] <= bx2 and by1 <= bbox_center[1] <= by2:
                        overlaps_yolo = True
                        break
                if overlaps_yolo:
                    continue
                results.append({
                    "class_name": "SUSPICIOUS_PAPER",
                    "confidence": 0.70,
                    "bbox": [x, y, x + cw, y + ch],
                    "centre": bbox_center
                })
        except Exception as e:
            logger.warning("Chit detection failed: %s", e)
        return results'''