"""
Pose estimation module for ISESS - uses MediaPipe Holistic for head turn detection.
Analyzes head orientation to detect cheating behaviors like looking at other students.
"""
import os
import sys
import logging
import time
from typing import Optional
from collections import defaultdict
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    POSE_FRAME_SKIP, HEAD_TURN_RATIO, HEAD_TURN_SUSTAIN,
    HEAD_TURN_PATTERN_COUNT, HEAD_TURN_PATTERN_WINDOW
)

logger = logging.getLogger(__name__)


class PoseEstimator:
    """
    Pose estimator using MediaPipe Holistic for head turn detection.
    Tracks head orientation patterns to identify suspicious behaviors.
    Detects:
        HEAD_TURN_SHORT   — brief glance left/right
        HEAD_TURN_LONG    — sustained turn (likely copying from neighbor)
        HEAD_TURN_PATTERN — repeated turns in a time window (systematic copying)
    """

    def __init__(self):
        self._holistic = None
        self._frame_count = 0

        # Per-seat tracking state
        self._head_turn_start: dict[str, float] = {}
        self._turn_history: dict[str, list[float]] = defaultdict(list)
        self._last_turn_direction: dict[str, Optional[str]] = {}

        try:
            import mediapipe as mp
            self._mp = mp
            self._holistic = mp.solutions.holistic.Holistic(
                min_detection_confidence=0.6,
                min_tracking_confidence=0.5
            )
            logger.info("MediaPipe Holistic initialized for pose estimation")
        except ImportError:
            logger.warning("MediaPipe not installed - pose estimation disabled")
        except Exception as e:
            logger.warning("Failed to initialize MediaPipe Holistic: %s", e)

    def estimate(self, frame: np.ndarray, seat_id: str) -> list[dict]:
        """
        Estimate pose for a frame and detect head turns.

        Args:
            frame:   BGR image as numpy array
            seat_id: Seat identifier used to track state per student

        Returns:
            List of event dicts with event_type, duration, direction
        """
        results = []

        if self._holistic is None:
            return results

        self._frame_count += 1
        if self._frame_count % POSE_FRAME_SKIP != 0:
            return results

        try:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            holistic_results = self._holistic.process(rgb_frame)

            if holistic_results.face_landmarks is None:
                return results

            landmarks = holistic_results.face_landmarks.landmark
            turn_events = self._detect_head_turn(landmarks, seat_id)
            results.extend(turn_events)

        except Exception as e:
            logger.warning("Pose estimation failed: %s", e)

        return results

    def _detect_head_turn(self, landmarks, seat_id: str) -> list[dict]:
        """
        Detect head turn behavior from facial landmarks.

        Uses nose offset relative to cheek width to determine horizontal
        head rotation. Emits events when a turn ends based on duration
        and tracks patterns of repeated turns.
        """
        events = []
        current_time = time.time()

        nose_tip    = landmarks[1]
        left_cheek  = landmarks[234]
        right_cheek = landmarks[454]

        face_width = abs(right_cheek.x - left_cheek.x)
        if face_width < 0.01:
            return events

        nose_offset = (nose_tip.x - left_cheek.x) / face_width

        turn_left  = nose_offset < (1 - HEAD_TURN_RATIO)
        turn_right = nose_offset > HEAD_TURN_RATIO
        is_turning = turn_left or turn_right
        direction  = "right" if turn_left else "left" if turn_right else None

        if is_turning:
            if seat_id not in self._head_turn_start:
                self._head_turn_start[seat_id] = current_time
                self._last_turn_direction[seat_id] = direction

        else:
            if seat_id in self._head_turn_start:
                start_time = self._head_turn_start[seat_id]
                duration = current_time - start_time

                event_type = "HEAD_TURN_LONG" if duration >= HEAD_TURN_SUSTAIN else "HEAD_TURN_SHORT"

                events.append({
                    "event_type": event_type,
                    "duration": duration,
                    "direction": self._last_turn_direction.get(seat_id, "unknown")
                })

                # Record in history for pattern detection
                self._turn_history[seat_id].append(current_time)

                # Prune old entries outside the pattern window
                cutoff = current_time - HEAD_TURN_PATTERN_WINDOW
                self._turn_history[seat_id] = [
                    t for t in self._turn_history[seat_id] if t > cutoff
                ]

                # Check for repeated turn pattern
                if len(self._turn_history[seat_id]) >= HEAD_TURN_PATTERN_COUNT:
                    events.append({
                        "event_type": "HEAD_TURN_PATTERN",
                        "duration": 0.0,
                        "direction": "multiple",
                        "turn_count": len(self._turn_history[seat_id])
                    })

                # Clear turn state
                del self._head_turn_start[seat_id]
                self._last_turn_direction.pop(seat_id, None)

        return events