"""
Incident scoring module for ISESS - enhanced with behavior pattern learning.

Adds:
- Pattern detection (repeated, escalation, rapid activity)
- Adaptive scoring based on behavior history
- Time-aware pattern detection
"""

import os
import sys
import logging
import time
from typing import Optional
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import INCIDENT_SCORES, SCORE_HIGH, SCORE_MEDIUM, SCORE_LOW

logger = logging.getLogger(__name__)


class IncidentScorer:

    def __init__(self):
        self._scores: dict[str, int] = {}
        self._recent_events: dict[str, list] = defaultdict(list)
        self._event_timestamps: dict[str, list] = defaultdict(list)  # 🔥 NEW

    # ─────────────────────────────────────────────
    # 🔥 BEHAVIOR PATTERN DETECTION
    # ─────────────────────────────────────────────
    def _detect_pattern(self, roll_no: str) -> Optional[str]:
        events = self._recent_events[roll_no]
        timestamps = self._event_timestamps[roll_no]

        # 🔹 Pattern 1: repeated short suspicious behavior
        if events.count("HEAD_TURN_SHORT") >= 3:
            return "REPEATED_SHORT_TURNS"

        # 🔹 Pattern 2: escalation (phone + strong head movement)
        if "PHONE_DETECTED" in events and "HEAD_TURN_PATTERN" in events:
            return "ESCALATION"

        # 🔹 Pattern 3: rapid suspicious activity (time-based)
        if len(timestamps) >= 4:
            recent_times = timestamps[-4:]
            if recent_times[-1] - recent_times[0] < 20:  # within 20 seconds
                return "RAPID_ACTIVITY"

        return None

    # ─────────────────────────────────────────────
    # MAIN PROCESS FUNCTION
    # ─────────────────────────────────────────────
    def process(self, roll_no: str, event_type: str) -> Optional[dict]:

        if event_type not in INCIDENT_SCORES:
            logger.debug("Unknown event type: %s", event_type)
            return None

        incident_config = INCIDENT_SCORES[event_type]
        score_delta = incident_config["score"]
        event_severity = incident_config["severity"]

        # Init
        if roll_no not in self._scores:
            self._scores[roll_no] = 0

        # ── Combination bonus (existing logic) ──
        recent = self._recent_events[roll_no]
        has_recent_phone = "PHONE_DETECTED" in recent
        is_head_turn = event_type in (
            "HEAD_TURN_LONG",
            "HEAD_TURN_SHORT",
            "HEAD_TURN_PATTERN"
        )

        if has_recent_phone and is_head_turn:
            score_delta *= 2
            logger.info(
                "Combination bonus — phone + %s for %s → %d",
                event_type, roll_no, score_delta
            )

        # ── Update history ──
        self._recent_events[roll_no].append(event_type)
        self._recent_events[roll_no] = self._recent_events[roll_no][-5:]

        self._event_timestamps[roll_no].append(time.time())
        self._event_timestamps[roll_no] = self._event_timestamps[roll_no][-5:]

        # ── 🔥 Pattern detection ──
        pattern = self._detect_pattern(roll_no)

        if pattern == "REPEATED_SHORT_TURNS":
            score_delta += 5
            logger.info("Pattern detected: REPEATED_SHORT_TURNS → +5")

        elif pattern == "ESCALATION":
            score_delta += 10
            logger.info("Pattern detected: ESCALATION → +10")

        elif pattern == "RAPID_ACTIVITY":
            score_delta += 7
            logger.info("Pattern detected: RAPID_ACTIVITY → +7")

        # ── Update score ──
        self._scores[roll_no] += score_delta
        total_score = self._scores[roll_no]

        # ── Severity tier ──
        if total_score >= SCORE_HIGH:
            severity = "HIGH"
        elif total_score >= SCORE_MEDIUM:
            severity = "MEDIUM"
        elif total_score >= SCORE_LOW:
            severity = "LOW"
        else:
            severity = "NONE"

        logger.info(
            "Incident scored: %s for %s — +%d → total %d (%s)",
            event_type, roll_no, score_delta, total_score, severity
        )

        return {
            "severity": severity,
            "score_delta": score_delta,
            "total_score": total_score,
            "event_severity": event_severity,
            "pattern_detected": pattern  # 🔥 NEW OUTPUT
        }

    # ─────────────────────────────────────────────
    # UTILITIES
    # ─────────────────────────────────────────────
    def get_score(self, roll_no: str) -> int:
        return self._scores.get(roll_no, 0)

    def reset(self, roll_no: str) -> None:
        self._scores.pop(roll_no, None)
        self._recent_events.pop(roll_no, None)
        self._event_timestamps.pop(roll_no, None)
        logger.debug("Score reset for %s", roll_no)

    def get_all_scores(self) -> dict[str, int]:
        return dict(self._scores)