"""
Attendance engine module for ISESS - orchestrates face recognition, liveness, and deepfake detection.
Manages the complete attendance workflow at the exam entry door with camera feed and overlays.
"""
import os
import sys
import time
import logging
import threading
from typing import Optional
from datetime import datetime

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    CAM_01_INDEX, CAM_RETRY_COUNT, CAM_RETRY_DELAY, ENV_A_PORT,
    ATTENDANCE_COOLDOWN, UNKNOWN_COOLDOWN, CONFIDENCE_THRESHOLD
)
import db
from .face_recognizer import FaceRecognizer
from .liveness import LivenessDetector
from .deepfake_detector import DeepfakeDetector

logger = logging.getLogger(__name__)

# Import SeatMapper with try/except for module isolation
try:
    from module_c.seat_mapper import SeatMapper
except ImportError:
    SeatMapper = None


class AttendanceEngine:
    """
    Main attendance engine that coordinates face recognition, liveness detection,
    deepfake detection, and seat assignment for exam entry.
    """

    def __init__(self, session_id: str):
        """
        Initialize the attendance engine with all detection components.

        Args:
            session_id: The exam session identifier
        """
        self.session_id = session_id
        self.recognizer = FaceRecognizer()
        self.liveness = LivenessDetector()
        self.deepfake = DeepfakeDetector()

        # Initialize seat mapper if available
        if SeatMapper is not None:
            self.seat_mapper = SeatMapper()
        else:
            self.seat_mapper = None

        self.cooldown: dict[str, float] = {}
        self.unknown_cooldown: float = 0.0
        self._running = False
        self._cap: Optional[cv2.VideoCapture] = None
        self._frame_count: int = 0  # for frame skipping

        # Start REST API thread
        self._start_rest_api()

        logger.info("AttendanceEngine initialized for session %s", session_id)

    def _open_camera(self) -> cv2.VideoCapture:
        """
        Open CAM-01 with retry logic.

        Returns:
            cv2.VideoCapture object

        Raises:
            RuntimeError: If camera cannot be opened after all retries
        """
        for attempt in range(1, CAM_RETRY_COUNT + 1):
            logger.info("Attempting to open CAM-01 (attempt %d/%d)", attempt, CAM_RETRY_COUNT)

            cap = cv2.VideoCapture(CAM_01_INDEX)
            if cap.isOpened():
                ret, _ = cap.read()
                if ret:
                    logger.info("CAM-01 opened successfully")
                    return cap
                cap.release()

            if attempt < CAM_RETRY_COUNT:
                logger.warning("CAM-01 not accessible, retrying in %.1f seconds...", CAM_RETRY_DELAY)
                time.sleep(CAM_RETRY_DELAY)

        raise RuntimeError(f"CAM-01 not accessible after {CAM_RETRY_COUNT} retries")

    def _start_rest_api(self) -> None:
        """Start the Flask REST API thread for seat map requests."""
        from flask import Flask, jsonify

        app = Flask(__name__)

        @app.route("/seat-map/<session_id>")
        def get_seat_map(session_id):
            return jsonify(db.get_seat_map(session_id))

        def run_api():
            app.run(host="0.0.0.0", port=ENV_A_PORT, threaded=True, use_reloader=False)

        api_thread = threading.Thread(target=run_api, daemon=True)
        api_thread.start()
        logger.info("REST API started on port %d", ENV_A_PORT)

    def _process_frame(self, frame: np.ndarray) -> None:
        """
        Process a single frame for face recognition and attendance marking.

        Args:
            frame: BGR image from camera
        """
        # Recognize faces in frame
        results = self.recognizer.recognize(frame)

        for result in results:
            roll_no = result["roll_no"]
            name = result["name"]
            confidence = result["confidence"]
            bbox = result["bbox"]  # (top, right, bottom, left)

            # Extract face region for overlay text position
            top, right, bottom, left = bbox

            # Handle unknown faces
            if roll_no == "UNKNOWN":
                current_time = time.time()
                if current_time - self.unknown_cooldown > UNKNOWN_COOLDOWN:
                    db.log_unknown(self.session_id)
                    self.unknown_cooldown = current_time
                    logger.info("Unknown face detected and logged")

                # Draw gray box for unknown
                cv2.rectangle(frame, (left, top), (right, bottom), (128, 128, 128), 2)
                cv2.putText(frame, "Unknown", (left, top - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (128, 128, 128), 1)
                continue

            # Check local cooldown
            current_time = time.time()
            if roll_no in self.cooldown:
                if current_time - self.cooldown[roll_no] < ATTENDANCE_COOLDOWN:
                    # Draw "Already marked" overlay
                    cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 255), 2)
                    cv2.putText(frame, "Already marked", (left, top - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                    continue

            # Check database for existing attendance
            if db.is_already_marked(roll_no, self.session_id):
                cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 255), 2)
                cv2.putText(frame, "Already marked", (left, top - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                continue

            # Check liveness
            try:
                is_live, ear_score = self.liveness.check(frame, bbox)
            except Exception as e:
                logger.warning("Liveness check failed: %s", e)
                is_live = True  # Allow through on error
                ear_score = 0.0

            if not is_live:
                cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)
                cv2.putText(frame, "Liveness failed", (left, top - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                logger.info("Liveness check failed for %s", roll_no)
                continue

            # Extract face crop for deepfake check
            face_crop = frame[top:bottom, left:right]

            if face_crop.size > 0:
                label, df_conf = self.deepfake.predict(face_crop)

                if label == "SPOOF":
                    cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)
                    cv2.putText(frame, "Spoof detected", (left, top - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                    logger.warning("Spoof detected for %s with confidence %.2f", roll_no, df_conf)
                    continue

            # Get seat assignment
            if self.seat_mapper:
                seat_no = self.seat_mapper.assign(roll_no)
            else:
                seat_no = "UNASSIGNED"

            # Mark attendance
            db.add_attendance(
                roll_no, name, seat_no, self.session_id,
                liveness_score=ear_score, match_confidence=confidence
            )

            # Update seat map
            db.upsert_seat_map(seat_no, roll_no, name, self.session_id)

            # Update cooldown
            self.cooldown[roll_no] = current_time

            # Draw success overlay
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
            text = f"{name} | Seat: {seat_no} | Conf: {confidence:.2f}"
            cv2.putText(frame, text, (left, top - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            # Speak welcome message
            self._speak(f"Welcome {name}, your seat is {seat_no}")

            logger.info("Attendance marked for %s (%s) - Seat %s", name, roll_no, seat_no)

    def _speak(self, text: str) -> None:
        """
        Speak text using pyttsx3 in a daemon thread.

        Args:
            text: Text to speak
        """
        def _speak_thread():
            try:
                import pyttsx3
                engine = pyttsx3.init()
                engine.say(text)
                engine.runAndWait()
            except Exception:
                # Silently fail - pyttsx3 may not work on all systems
                pass

        thread = threading.Thread(target=_speak_thread, daemon=True)
        thread.start()

    def run(self) -> None:
        """
        Main run loop - opens camera and processes frames until stopped.
        """
        self._running = True
        self._cap = self._open_camera()

        logger.info("Starting attendance processing loop")
        print(f"\n{'='*60}")
        print(f"ISESS Attendance System - Session: {self.session_id}")
        print(f"Press 'q' to quit")
        print(f"{'='*60}\n")

        while self._running:
            ret, frame = self._cap.read()

            if not ret:
                logger.warning("CAM-01 frame read failed — retrying")
                time.sleep(0.5)
                continue

            self._frame_count += 1

            # Display every frame for smooth preview
            # But only run heavy face recognition every 3rd frame
            if self._frame_count % 3 == 0:
                self._process_frame(frame)

            cv2.imshow("ISESS — Attendance", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                logger.info("Quit requested by user")
                break

        self.stop()

    def stop(self) -> None:
        """Stop the attendance engine and release resources."""
        self._running = False

        if self._cap:
            self._cap.release()

        cv2.destroyAllWindows()
        logger.info("AttendanceEngine stopped")