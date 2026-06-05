import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pytest
from unittest.mock import patch

from module_b.incident_scorer import IncidentScorer


# -------------------------------
# FIXTURE
# -------------------------------
@pytest.fixture
def scorer():
    return IncidentScorer()


# -------------------------------
# MOCKS (MATCH REAL STRUCTURE)
# -------------------------------

def fake_detection(frame):
    return [
        {
            "class_name": "cell phone",
            "confidence": 0.95,
            "bbox": [0, 0, 10, 10],
            "centre": (5, 5)
        }
    ]


def fake_head_turn(frame):
    return [{"event": "HEAD_TURN_LONG"}]


# -------------------------------
# UNIT TESTS
# -------------------------------

def test_phone_detection(scorer):
    result = scorer.process("ROLL001", "PHONE_DETECTED")
    assert result is not None
    assert result["total_score"] == 5


def test_head_turn_after_phone(scorer):
    scorer.process("ROLL001", "PHONE_DETECTED")
    result = scorer.process("ROLL001", "HEAD_TURN_LONG")
    assert result["total_score"] == 9


def test_unknown_event(scorer):
    assert scorer.process("ROLL001", "LAP_LOOK") is None


# -------------------------------
# FIXED: OBJECT DETECTOR → SCORER
# -------------------------------

@patch("module_b.object_detector.ObjectDetector.detect", side_effect=fake_detection)
def test_object_detector_to_scorer(mock_detect, scorer):
    frame = "dummy_frame"

    detections = mock_detect(frame)

    result = None
    for d in detections:
        if d.get("class_name") in ["cell phone", "mobile_phone"]:
            result = scorer.process("ROLL001", "PHONE_DETECTED")

    assert result is not None
    assert result["total_score"] == 5


# -------------------------------
# HEAD MOVEMENT TEST
# -------------------------------

def test_head_turn_pipeline(scorer):
    detections = fake_head_turn("frame")

    for d in detections:
        result = scorer.process("ROLL001", d["event"])

    assert result is not None
    assert result["score_delta"] > 0


# -------------------------------
# STRESS TEST
# -------------------------------

def test_multiple_events_accumulation(scorer):
    for _ in range(10):
        scorer.process("ROLL001", "HEAD_TURN_PATTERN")

    result = scorer.process("ROLL001", "HEAD_TURN_PATTERN")
    assert result["total_score"] > 0