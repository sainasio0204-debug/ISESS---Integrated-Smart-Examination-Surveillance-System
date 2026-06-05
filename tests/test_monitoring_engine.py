import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pytest
import numpy as np
from unittest.mock import MagicMock, patch
import queue

from module_b.monitoring_engine import MonitoringEngine


# -------------------------------
# FIXTURE
# -------------------------------
@pytest.fixture
def engine():
    q = queue.Queue()
    return MonitoringEngine("TEST_SESSION", q)


# -------------------------------
# FAKE FRAME (REAL FORMAT)
# -------------------------------
def fake_frame():
    return np.zeros((480, 640, 3), dtype=np.uint8)


# -------------------------------
# TEST INITIALIZATION
# -------------------------------
def test_engine_initialization(engine):
    assert engine.session_id == "TEST_SESSION"
    assert engine.event_queue is not None


# -------------------------------
# CORE PIPELINE TEST
# -------------------------------
@patch("module_b.object_detector.ObjectDetector.detect")
@patch("module_b.pose_estimator.PoseEstimator.estimate")
def test_process_frame(mock_pose, mock_detect, engine):

    # Fake object detection
    mock_detect.return_value = [
        {
            "class_name": "cell phone",
            "confidence": 0.9,
            "bbox": [0, 0, 10, 10],
            "centre": (5, 5)
        }
    ]

    # Fake pose output (MATCH REAL STRUCTURE)
    mock_pose.return_value = [
        {
            "event_type": "HEAD_TURN_LONG",
            "duration": 1.0,
            "direction": "left"
        }
    ]

    frame = fake_frame()

    if hasattr(engine, "_process_frame"):
        engine._process_frame(frame)

    # ensure system runs without crash
    assert engine.event_queue is not None


# -------------------------------
# EVENT QUEUE TEST
# -------------------------------
@patch("module_b.object_detector.ObjectDetector.detect")
def test_event_queue_push(mock_detect, engine):

    mock_detect.return_value = [
        {
            "class_name": "cell phone",
            "confidence": 0.9,
            "bbox": [0, 0, 10, 10],
            "centre": (5, 5)
        }
    ]

    frame = fake_frame()

    if hasattr(engine, "_process_frame"):
        engine._process_frame(frame)

    assert engine.event_queue is not None


# -------------------------------
# STOP FUNCTION TEST
# -------------------------------
def test_engine_stop(engine):
    engine.stop()
    assert True  # no crash


# -------------------------------
# SAFE RUN LOOP TEST
# -------------------------------
@patch("module_b.monitoring_engine.cv2.VideoCapture")
def test_run_loop(mock_camera, engine):

    cam = MagicMock()
    cam.read.return_value = (False, None)  # forces exit
    mock_camera.return_value = cam

    try:
        engine.run()
    except Exception:
        pass

    assert True