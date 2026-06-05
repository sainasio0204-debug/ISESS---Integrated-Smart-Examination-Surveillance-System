import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pytest
from module_b.incident_scorer import IncidentScorer


# -------------------------------
# FIXTURE
# -------------------------------
@pytest.fixture
def scorer():
    return IncidentScorer()


# -------------------------------
# TESTS
# -------------------------------

def test_phone_detection(scorer):
    result = scorer.process('ROLL001', 'PHONE_DETECTED')

    assert result is not None
    assert result['score_delta'] == 5
    assert result['total_score'] == 5
    assert result['event_severity'] == 'HIGH'


def test_head_turn_after_phone_doubling(scorer):
    scorer.process('ROLL001', 'PHONE_DETECTED')
    result = scorer.process('ROLL001', 'HEAD_TURN_LONG')

    assert result is not None
    assert result['score_delta'] == 4  # doubled
    assert result['total_score'] == 9


def test_head_turn_pattern(scorer):
    scorer.process('ROLL001', 'PHONE_DETECTED')
    scorer.process('ROLL001', 'HEAD_TURN_LONG')
    result = scorer.process('ROLL001', 'HEAD_TURN_PATTERN')

    assert result is not None
    assert result['score_delta'] == 8
    assert result['total_score'] == 17
    assert result['severity'] == 'HIGH'


def test_unknown_event_returns_none(scorer):
    result = scorer.process('ROLL001', 'LAP_LOOK')
    assert result is None


def test_multiple_students_isolation(scorer):
    scorer.process('ROLL001', 'PHONE_DETECTED')
    result = scorer.process('ROLL002', 'HEAD_TURN_LONG')

    # Ensure independent tracking
    assert result is not None
    assert result['total_score'] > 0