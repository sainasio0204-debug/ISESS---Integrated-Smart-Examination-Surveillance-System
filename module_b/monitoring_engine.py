"""
Monitoring engine module for ISESS - orchestrates object detection, pose estimation, and incident handling.
Main processing loop for CAM-02 inside the exam hall with real-time incident detection and alerting.
"""
import os
import sys
import time
import logging
import queue
from datetime import datetime
from typing import Optional

import cv2
import numpy as np
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    CAM_02_URL, CAM_FALLBACK_INDEX, CAM_RETRY_COUNT, CAM_RETRY_DELAY,
    DASHBOARD_PORT, CALIBRATION_SECONDS
)
import db
from .object_detector import ObjectDetector
from .pose_estimator import PoseEstimator
from .incident_scorer import IncidentScorer
from .clip_saver import ClipSaver

logger = logging.getLogger(__name__)

# Forward declaration for type hints
class SeatMapper: pass
class EventCorrelator: pass


class MonitoringEngine:
    """
    Main monitoring engine that coordinates object detection, pose estimation,
    incident scoring, and clip saving for exam hall surveillance.

    States:
        WAITING     — camera live, teacher observes, no processing
        CALIBRATING — teacher pressed SPACE, 4-min countdown, ring buffer fills
        DETECTING   — full detection active
    """

    def __init__(self, session_id: str, event_queue: queue.Queue):
        self.session_id = session_id
        self.event_queue = event_queue

        self.detector = ObjectDetector()
        self.pose = PoseEstimator()
        self.scorer = IncidentScorer()
        self.clip_saver = ClipSaver()

        self.seat_mapper: Optional[SeatMapper] = None
        self.correlator: Optional[EventCorrelator] = None

        self._running = False
        self._cap: Optional[cv2.VideoCapture] = None

        # State machine
        self._waiting = True        # waiting for teacher to press SPACE
        self._calibrating = False   # 4-min countdown running
        self._detecting = False     # actual detection active
        self._calibration_start: Optional[float] = None
        self._exam_start_time: Optional[float] = None

        logger.info("MonitoringEngine initialized for session %s", session_id)

    def set_seat_mapper(self, sm: SeatMapper) -> None:
        self.seat_mapper = sm

    def set_event_correlator(self, ec: EventCorrelator) -> None:
        self.correlator = ec

    def _open_camera(self) -> cv2.VideoCapture:
        sources = []
        if CAM_02_URL:
            sources.append(("IP stream", CAM_02_URL))
        sources.append(("local webcam", CAM_FALLBACK_INDEX))

        for source_label, source in sources:
            for attempt in range(1, CAM_RETRY_COUNT + 1):
                logger.info("Attempting to open CAM-02 %s (attempt %d/%d)",
                            source_label, attempt, CAM_RETRY_COUNT)
                cap = cv2.VideoCapture(source)
                if cap.isOpened():
                    for _ in range(10):
                        cap.grab()
                    ret, _ = cap.read()
                    if ret:
                        logger.info("CAM-02 opened via %s", source_label)
                        return cap
                cap.release()
                if attempt < CAM_RETRY_COUNT:
                    time.sleep(CAM_RETRY_DELAY)

        raise RuntimeError(
            "CAM-02 not accessible. "
            "Set CAM_02_URL in .env or connect a local webcam."
        )

    def _push_incident(self, incident_payload: dict) -> None:
        try:
            url = "http://localhost:{}/api/incident".format(DASHBOARD_PORT)
            resp = requests.post(url, json=incident_payload, timeout=2.0)
            if resp.status_code != 200:
                logger.warning("Dashboard returned status %d", resp.status_code)
        except requests.exceptions.RequestException as e:
            logger.warning("Could not reach dashboard: %s", e)

        try:
            self.event_queue.put_nowait(incident_payload)
        except queue.Full:
            logger.warning("Event queue full, dropping incident")

    def _process_frame(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]

        # Push frame to ring buffer
        self.clip_saver.push(frame)

        # Run object detection
        detections = self.detector.detect(frame)

        for det in detections:
            cx, cy = det["centre"]

            if self.correlator:
                seat_no, roll_no, name = self.correlator.resolve(cx, cy, w, h)
            else:
                seat_no, roll_no, name = "UNKNOWN_ZONE", "UNIDENTIFIED", "Unknown"

            event_type = det["class_name"].upper().replace(" ", "_")
            if event_type == "CELL_PHONE":
                event_type = "PHONE_DETECTED"

            score_result = self.scorer.process(roll_no, event_type)
            if score_result is None:
                continue

            clip_path = self.clip_saver.save_clip(
                self.session_id, seat_no, event_type, self._cap
            )

            incident_id = db.add_incident(
                roll_no, name, seat_no, event_type,
                score_result["severity"], score_result["score_delta"],
                score_result["total_score"], self.session_id, clip_path
            )

            self._push_incident({
                "incident_id": incident_id,
                "roll_no": roll_no,
                "name": name,
                "seat_no": seat_no,
                "event_type": event_type,
                "severity": score_result["severity"],
                "total_score": score_result["total_score"],
                "timestamp": datetime.now().isoformat(),
                "session_id": self.session_id
            })

            color = self._get_severity_color(score_result["severity"])
            x1, y1, x2, y2 = det["bbox"]
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = "{} | {} | {}".format(name, seat_no, event_type)
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # Run pose estimation per seat zone
        if self.seat_mapper and self.seat_mapper._zones:
            for seat_no, zone in self.seat_mapper._zones.items():
                pose_events = self.pose.estimate(frame, seat_no)

                for pe in pose_events:
                    if self.correlator:
                        roll_no, name = self.correlator.seat_to_student(seat_no)
                    else:
                        roll_no, name = "UNIDENTIFIED", "Unknown"

                    score_result = self.scorer.process(roll_no, pe["event_type"])
                    if score_result is None:
                        continue

                    db.add_incident(
                        roll_no, name, seat_no, pe["event_type"],
                        score_result["severity"], score_result["score_delta"],
                        score_result["total_score"], self.session_id
                    )

                    self._push_incident({
                        "roll_no": roll_no,
                        "name": name,
                        "seat_no": seat_no,
                        "event_type": pe["event_type"],
                        "severity": score_result["severity"],
                        "total_score": score_result["total_score"],
                        "timestamp": datetime.now().isoformat(),
                        "session_id": self.session_id
                    })

    def _get_severity_color(self, severity: str) -> tuple:
        colors = {
            "HIGH":   (0, 0, 255),
            "MEDIUM": (0, 165, 255),
            "LOW":    (0, 255, 255),
            "NONE":   (0, 255, 0)
        }
        return colors.get(severity, (255, 255, 255))

    def _draw_overlay(self, frame: np.ndarray) -> None:
        """Draw current state overlay on frame."""

        if self._waiting:
            cv2.putText(frame,
                "WAITING — Press SPACE when exam papers distributed",
                (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(frame,
                "Ensure all students are seated before starting",
                (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 200), 1)

        elif self._calibrating:
            elapsed = time.time() - self._calibration_start
            remaining = max(0, CALIBRATION_SECONDS - elapsed)
            mins = int(remaining // 60)
            secs = int(remaining % 60)
            cv2.putText(frame,
                "CALIBRATING — Detection starts in {:02d}:{:02d}".format(mins, secs),
                (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
            cv2.putText(frame,
                "System is analysing normal exam scene...",
                (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 1)

        elif self._detecting:
            elapsed = time.time() - self._exam_start_time
            mins = int(elapsed // 60)
            secs = int(elapsed % 60)
            cv2.putText(frame,
                "DETECTION ACTIVE | Exam time: {:02d}:{:02d}".format(mins, secs),
                (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    def run(self) -> None:
        self._running = True
        self._cap = self._open_camera()

        logger.info("Starting monitoring loop")
        print("\n" + "=" * 60)
        print("ISESS Monitoring System - Session: {}".format(self.session_id))
        print("Press SPACE when exam papers are distributed")
        print("Press Q to quit")
        print("=" * 60 + "\n")
        print("WAITING — Press SPACE to begin calibration...")

        while self._running:
            ret, frame = self._cap.read()
            if not ret:
                logger.warning("CAM-02 frame read failed")
                time.sleep(0.5)
                continue

            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                logger.info("Quit requested by user")
                break

            # ── STATE 1: WAITING ──
            if self._waiting:
                # Ring buffer fills even during wait
                self.clip_saver.push(frame)

                if key == ord(' '):
                    self._waiting = False
                    self._calibrating = True
                    self._calibration_start = time.time()
                    print("\n" + "=" * 60)
                    print("CALIBRATION STARTED — Analysing normal scene...")
                    print("Detection will begin automatically in {} minutes".format(
                        CALIBRATION_SECONDS // 60))
                    print("=" * 60 + "\n")
                    logger.info("Calibration started by operator")

            # ── STATE 2: CALIBRATING ──
            elif self._calibrating:
                # Keep filling ring buffer with pre-exam footage
                self.clip_saver.push(frame)

                elapsed = time.time() - self._calibration_start
                if elapsed >= CALIBRATION_SECONDS:
                    self._calibrating = False
                    self._detecting = True
                    self._exam_start_time = time.time()
                    print("\n" + "=" * 60)
                    print("CALIBRATION COMPLETE — Detection is now ACTIVE")
                    print("=" * 60 + "\n")
                    logger.info("Calibration complete, detection activated")

            # ── STATE 3: DETECTING ──
            elif self._detecting:
                self._process_frame(frame)

            # Draw state overlay and show frame
            self._draw_overlay(frame)
            cv2.imshow("ISESS — Monitoring", frame)

        self.stop()

    def stop(self) -> None:
        self._running = False
        if self._cap:
            self._cap.release()
        cv2.destroyAllWindows()
        logger.info("MonitoringEngine stopped")