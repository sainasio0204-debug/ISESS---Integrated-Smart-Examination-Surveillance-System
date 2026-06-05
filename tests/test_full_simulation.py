import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pytest
from module_b.incident_scorer import IncidentScorer


# -------------------------------
# SIMULATED STUDENTS
# -------------------------------
students = ["ROLL001", "ROLL002", "ROLL003"]


# -------------------------------
# SIMULATION TEST
# -------------------------------
def test_full_exam_simulation():

    scorer = IncidentScorer()

    # Simulate timeline of events
    events = [
        ("ROLL001", "PHONE_DETECTED"),
        ("ROLL001", "HEAD_TURN_LONG"),
        ("ROLL002", "HEAD_TURN_SHORT"),
        ("ROLL003", "HEAD_TURN_PATTERN"),
        ("ROLL001", "HEAD_TURN_PATTERN"),
        ("ROLL002", "HEAD_TURN_PATTERN"),
        ("ROLL003", "PHONE_DETECTED"),
        ("ROLL003", "HEAD_TURN_LONG"),
    ]

    results = {}

    for roll, event in events:
        res = scorer.process(roll, event)
        if res:
            results[roll] = res

    # -------------------------------
    # ASSERTIONS
    # -------------------------------

    # All students should have scores
    assert len(results) == 3

    # Check escalation
    assert results["ROLL001"]["total_score"] > 5
    assert results["ROLL003"]["total_score"] > 5

    # Ensure no crash and valid output
    for r in results.values():
        assert "total_score" in r
        assert r["total_score"] >= 0


# -------------------------------
# HEAVY STRESS SIMULATION
# -------------------------------
def test_heavy_simulation():

    scorer = IncidentScorer()

    # simulate 100 events
    for i in range(100):
        roll = f"ROLL{i % 5}"  # 5 students
        scorer.process(roll, "HEAD_TURN_PATTERN")

    # check system stability
    result = scorer.process("ROLL1", "HEAD_TURN_PATTERN")

    assert result is not None
    assert result["total_score"] > 0