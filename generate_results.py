"""
generate_results.py
-------------------
ISESS Research Paper Results Generator

Reads ALL sessions from isess.db cumulatively and generates:
  - Metrics summary (accuracy, confidence, timing, incidents)
  - 7 graphs ready for research paper
  - Per-session breakdown table

Usage:
    conda activate isess_a
    python generate_results.py

Output folder: results/
    metrics_summary.txt
    session_breakdown.txt
    confidence_distribution.png
    incident_timeline.png
    incidents_by_type.png
    incidents_by_severity.png
    attendance_timing.png
    risk_score_per_student.png
    recognition_rate_per_session.png
"""

import os
import sys
import sqlite3
from datetime import datetime
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import DB_PATH

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 🔥 Dynamic output folder based on DB
if "simulation" in DB_PATH:
    OUTPUT_DIR = os.path.join(BASE_DIR, "results")
else:
    OUTPUT_DIR = os.path.join(BASE_DIR, "results_real")

os.makedirs(OUTPUT_DIR, exist_ok=True)

SEVERITY_COLORS = {
    "HIGH":   "#e74c3c",
    "MEDIUM": "#e67e22",
    "LOW":    "#f1c40f",
    "NONE":   "#2ecc71"
}

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor":   "white",
    "axes.grid":        True,
    "grid.alpha":       0.3,
    "font.size":        11,
})


# ════════════════════════════════════════════════════════════════
# DATABASE
# ════════════════════════════════════════════════════════════════
def fetch(query, params=()):
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(query, params).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def load_all():
    return (
        fetch("SELECT * FROM sessions       ORDER BY start_time"),
        fetch("SELECT * FROM attendance_log ORDER BY time_in"),
        fetch("SELECT * FROM incidents      ORDER BY timestamp"),
        fetch("SELECT * FROM students"),
        fetch("SELECT * FROM unknown_log"),
    )


# ════════════════════════════════════════════════════════════════
# METRICS
# ════════════════════════════════════════════════════════════════
def attendance_metrics(sessions, attendance, students, unknown):
    enrolled_rolls = {s["roll_no"] for s in students}
    marked_rolls   = {a["roll_no"] for a in attendance}
    sess_map       = {s["session_id"]: s for s in sessions}

    # Per-session recognition rates
    att_by_sess = defaultdict(list)
    for a in attendance:
        att_by_sess[a["session_id"]].append(a)

    per_session_rates = []
    for sid, atts in att_by_sess.items():
        correctly = len({a["roll_no"] for a in atts} & enrolled_rolls)
        rate = (correctly / len(enrolled_rolls) * 100) if enrolled_rolls else 0
        per_session_rates.append(rate)

    confidences = [a["match_confidence"] for a in attendance if a["match_confidence"] > 0]
    above_thresh = sum(1 for c in confidences if c >= 0.65)

    timing_deltas = []
    for a in attendance:
        sess = sess_map.get(a["session_id"])
        if not sess or not sess.get("start_time") or not a.get("time_in"):
            continue
        try:
            t0    = datetime.fromisoformat(sess["start_time"])
            t_in  = datetime.fromisoformat(a["time_in"])
            delta = (t_in - t0).total_seconds()
            if 0 < delta < 3600:
                timing_deltas.append(delta)
        except Exception:
            pass

    liveness = [a["liveness_score"] for a in attendance if a["liveness_score"] > 0]

    return {
        "total_enrolled":         len(students),
        "total_sessions":         len(sessions),
        "total_attendance_logs":  len(attendance),
        "unique_students_marked": len(marked_rolls & enrolled_rolls),
        "false_accepts":          len(marked_rolls - enrolled_rolls),
        "missed_students":        len(enrolled_rolls - marked_rolls),
        "avg_recognition_rate":   round(float(np.mean(per_session_rates)), 2) if per_session_rates else 0,
        "per_session_rates":      per_session_rates,
        "confidences":            confidences,
        "avg_confidence":         round(float(np.mean(confidences)), 4) if confidences else 0,
        "min_confidence":         round(float(np.min(confidences)), 4)  if confidences else 0,
        "max_confidence":         round(float(np.max(confidences)), 4)  if confidences else 0,
        "precision_pct":          round(above_thresh / len(confidences) * 100, 2) if confidences else 0,
        "timing_deltas":          timing_deltas,
        "avg_time_to_mark_secs":  round(float(np.mean(timing_deltas)), 2) if timing_deltas else 0,
        "min_time_secs":          round(float(np.min(timing_deltas)), 2)  if timing_deltas else 0,
        "max_time_secs":          round(float(np.max(timing_deltas)), 2)  if timing_deltas else 0,
        "avg_liveness_score":     round(float(np.mean(liveness)), 4) if liveness else 0,
        "unknown_detections":     len(unknown),
    }


def incident_metrics(incidents, students):
    by_type     = defaultdict(int)
    by_severity = defaultdict(int)
    by_student  = defaultdict(int)
    by_student_name      = {}
    scores_per_student   = defaultdict(list)

    for inc in incidents:
        by_type[inc["event_type"]]   += 1
        by_severity[inc["severity"]] += 1
        by_student[inc["roll_no"]]   += 1
        by_student_name[inc["roll_no"]] = inc["name"]
        scores_per_student[inc["roll_no"]].append(inc["total_score"])

    max_scores = {r: max(s) for r, s in scores_per_student.items()}
    unique_sessions = len(set(i["session_id"] for i in incidents))

    return {
        "total_incidents":           len(incidents),
        "by_type":                   dict(by_type),
        "by_severity":               dict(by_severity),
        "by_student":                dict(by_student),
        "by_student_name":           by_student_name,
        "max_scores":                max_scores,
        "high_count":                by_severity.get("HIGH", 0),
        "medium_count":              by_severity.get("MEDIUM", 0),
        "low_count":                 by_severity.get("LOW", 0),
        "avg_incidents_per_session": round(len(incidents) / max(unique_sessions, 1), 2),
    }


def classification_metrics(incidents, students, threshold=10):
    from collections import defaultdict

    actual_cheaters = set(i["roll_no"] for i in incidents)

    scores = defaultdict(int)
    for i in incidents:
        scores[i["roll_no"]] = max(scores[i["roll_no"]], i["total_score"])

    predicted_cheaters = set(r for r, s in scores.items() if s >= threshold)

    all_students = set(s["roll_no"] for s in students)

    TP = len(actual_cheaters & predicted_cheaters)
    FP = len(predicted_cheaters - actual_cheaters)
    FN = len(actual_cheaters - predicted_cheaters)
    TN = len(all_students - actual_cheaters - predicted_cheaters)

    precision = TP / (TP + FP) if TP + FP else 0
    recall = TP / (TP + FN) if TP + FN else 0
    f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0

    return {
        "TP": TP,
        "FP": FP,
        "FN": FN,
        "TN": TN,
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1_score": round(f1, 3)
    }


def session_breakdown(sessions, attendance, incidents):
    att_by_sess = defaultdict(list)
    inc_by_sess = defaultdict(list)
    for a in attendance:
        att_by_sess[a["session_id"]].append(a)
    for i in incidents:
        inc_by_sess[i["session_id"]].append(i)

    rows = []
    for sess in sessions:
        sid  = sess["session_id"]
        atts = att_by_sess[sid]
        incs = inc_by_sess[sid]

        duration = "N/A"
        if sess.get("start_time") and sess.get("end_time"):
            try:
                t0 = datetime.fromisoformat(sess["start_time"])
                t1 = datetime.fromisoformat(sess["end_time"])
                duration = f"{round((t1-t0).total_seconds()/60, 1)}m"
            except Exception:
                pass

        confs    = [a["match_confidence"] for a in atts if a["match_confidence"] > 0]
        avg_conf = round(float(np.mean(confs)), 3) if confs else 0

        rows.append({
            "session_id": sid[-12:],
            "subject":    sess.get("subject", "N/A"),
            "status":     sess.get("status", "N/A"),
            "duration":   duration,
            "present":    len(set(a["roll_no"] for a in atts)),
            "avg_conf":   avg_conf,
            "incidents":  len(incs),
            "high":       sum(1 for i in incs if i["severity"] == "HIGH"),
            "medium":     sum(1 for i in incs if i["severity"] == "MEDIUM"),
            "low":        sum(1 for i in incs if i["severity"] == "LOW"),
        })
    return rows


# ════════════════════════════════════════════════════════════════
# PLOTS
# ════════════════════════════════════════════════════════════════
def _save(fig, filename):
    path = os.path.join(OUTPUT_DIR, filename)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [SAVED] {path}")


def plot_confidence_distribution(confidences):
    if not confidences:
        print("  [SKIP] confidence_distribution — no data")
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(confidences, bins=20, color="#3498db", edgecolor="white", alpha=0.85)
    mean_c = np.mean(confidences)
    ax.axvline(mean_c, color="#e74c3c", linestyle="--", linewidth=2,
               label=f"Mean = {mean_c:.3f}")
    ax.axvline(0.65, color="#27ae60", linestyle=":", linewidth=2,
               label="Threshold = 0.65")
    ax.set_xlabel("Match Confidence Score")
    ax.set_ylabel("Count")
    ax.set_title("Face Recognition Confidence Distribution\n(All Sessions Combined)")
    ax.legend()
    _save(fig, "confidence_distribution.png")


def plot_attendance_timing(timing_deltas):
    if not timing_deltas:
        print("  [SKIP] attendance_timing — no data")
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(timing_deltas, bins=15, color="#9b59b6", edgecolor="white", alpha=0.85)
    mean_t = np.mean(timing_deltas)
    ax.axvline(mean_t, color="#e74c3c", linestyle="--", linewidth=2,
               label=f"Mean = {mean_t:.1f}s")
    ax.set_xlabel("Seconds from Session Start to Attendance Marked")
    ax.set_ylabel("Count")
    ax.set_title("Attendance Marking Time Distribution\n(All Sessions Combined)")
    ax.legend()
    _save(fig, "attendance_timing.png")


def plot_recognition_rate_per_session(per_session_rates):
    if not per_session_rates:
        print("  [SKIP] recognition_rate_per_session — no data")
        return
    x = list(range(1, len(per_session_rates) + 1))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x, per_session_rates, marker="o", color="#3498db",
            linewidth=2, markersize=8)
    ax.axhline(np.mean(per_session_rates), color="#e74c3c", linestyle="--",
               linewidth=1.5, label=f"Mean = {np.mean(per_session_rates):.1f}%")
    ax.set_ylim(0, 110)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Session {i}" for i in x], rotation=15)
    ax.set_ylabel("Recognition Rate (%)")
    ax.set_title("Face Recognition Rate per Session")
    ax.legend()
    _save(fig, "recognition_rate_per_session.png")


def plot_incident_timeline(incidents, sessions):
    if not incidents:
        print("  [SKIP] incident_timeline — no data")
        return
    sess_map = {s["session_id"]: s for s in sessions}
    by_sess  = defaultdict(list)
    for inc in incidents:
        by_sess[inc["session_id"]].append(inc)

    fig, ax = plt.subplots(figsize=(12, max(4, len(by_sess) * 1.2)))
    y_labels = []

    for idx, (sid, incs) in enumerate(by_sess.items()):
        sess  = sess_map.get(sid, {})
        label = f"{sess.get('subject','?')} ({sid[-6:]})"
        y_labels.append(label)
        t0 = None
        if sess.get("start_time"):
            try:
                t0 = datetime.fromisoformat(sess["start_time"])
            except Exception:
                pass
        for inc in incs:
            try:
                t   = datetime.fromisoformat(inc["timestamp"])
                x   = (t - t0).total_seconds() / 60 if t0 else 0
                col = SEVERITY_COLORS.get(inc["severity"], "#95a5a6")
                ax.scatter(x, idx, color=col, s=90, zorder=3, alpha=0.85)
            except Exception:
                pass

    patches = [mpatches.Patch(color=v, label=k) for k, v in SEVERITY_COLORS.items()]
    ax.legend(handles=patches, title="Severity", loc="upper right")
    ax.set_yticks(range(len(y_labels)))
    ax.set_yticklabels(y_labels)
    ax.set_xlabel("Minutes into Session")
    ax.set_title("Incident Timeline — All Sessions")
    _save(fig, "incident_timeline.png")


def plot_incidents_by_type(by_type):
    if not by_type:
        print("  [SKIP] incidents_by_type — no data")
        return
    labels = list(by_type.keys())
    values = list(by_type.values())
    colors = ["#3498db", "#e74c3c", "#2ecc71", "#e67e22",
              "#9b59b6", "#1abc9c", "#f39c12"]
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(labels, values, color=colors[:len(labels)],
                  edgecolor="white", width=0.6)
    ax.bar_label(bars, padding=3)
    ax.set_xlabel("Incident Type")
    ax.set_ylabel("Total Count")
    ax.set_title("Incidents by Type — All Sessions Combined")
    plt.xticks(rotation=25, ha="right")
    _save(fig, "incidents_by_type.png")


def plot_incidents_by_severity(by_severity):
    if not by_severity:
        print("  [SKIP] incidents_by_severity — no data")
        return
    labels = [k for k in ["HIGH", "MEDIUM", "LOW", "NONE"] if k in by_severity]
    values = [by_severity[k] for k in labels]
    colors = [SEVERITY_COLORS[k] for k in labels]

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    bars = axes[0].bar(labels, values, color=colors, edgecolor="white", width=0.5)
    axes[0].bar_label(bars, padding=3)
    axes[0].set_title("Incidents by Severity (Bar)")
    axes[0].set_ylabel("Count")

    axes[1].pie(values, labels=labels, colors=colors, autopct="%1.1f%%",
                startangle=140, wedgeprops=dict(edgecolor="white"))
    axes[1].set_title("Incidents by Severity (Pie)")
    fig.suptitle("Severity Distribution — All Sessions", fontsize=13, fontweight="bold")
    _save(fig, "incidents_by_severity.png")


def plot_risk_scores(max_scores, by_student_name):
    if not max_scores:
        print("  [SKIP] risk_score_per_student — no data")
        return
    rolls  = list(max_scores.keys())
    scores = [max_scores[r] for r in rolls]
    names  = [by_student_name.get(r, r)[:15] for r in rolls]
    colors = ["#e74c3c" if s >= 10 else "#e67e22" if s >= 7
              else "#f1c40f" if s >= 4 else "#2ecc71" for s in scores]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(names, scores, color=colors, edgecolor="white", width=0.6)
    ax.bar_label(bars, padding=3)
    ax.axhline(10, color="#e74c3c", linestyle="--", linewidth=1.5, label="HIGH (10)")
    ax.axhline(7,  color="#e67e22", linestyle="--", linewidth=1.5, label="MEDIUM (7)")
    ax.axhline(4,  color="#f1c40f", linestyle="--", linewidth=1.5, label="LOW (4)")
    ax.set_xlabel("Student")
    ax.set_ylabel("Max Cumulative Risk Score")
    ax.set_title("Maximum Risk Score per Student — All Sessions")
    ax.legend(loc="upper right")
    plt.xticks(rotation=20, ha="right")
    _save(fig, "risk_score_per_student.png")


def plot_confusion_matrix(cls_m):
    fig, ax = plt.subplots()

    matrix = [
        [cls_m["TP"], cls_m["FP"]],
        [cls_m["FN"], cls_m["TN"]],
    ]

    ax.imshow(matrix)

    labels = [["TP", "FP"], ["FN", "TN"]]

    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{labels[i][j]}\n{matrix[i][j]}",
                    ha="center", va="center")

    ax.set_title("Confusion Matrix")

    _save(fig, "confusion_matrix.png")


# ════════════════════════════════════════════════════════════════
# TEXT REPORTS
# ════════════════════════════════════════════════════════════════
def write_metrics_summary(att_m, inc_m, cls_m):
    path  = os.path.join(OUTPUT_DIR, "metrics_summary.txt")
    lines = [
        "=" * 65,
        "  ISESS — RESEARCH PAPER METRICS SUMMARY",
        f"  Generated : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "=" * 65, "",
        "─── FACE RECOGNITION & ATTENDANCE ─────────────────────────",
        f"  Total students enrolled          : {att_m['total_enrolled']}",
        f"  Total sessions run               : {att_m['total_sessions']}",
        f"  Total attendance logs            : {att_m['total_attendance_logs']}",
        f"  Unique students correctly marked : {att_m['unique_students_marked']}",
        f"  False accepts (not enrolled)     : {att_m['false_accepts']}",
        f"  Students never marked            : {att_m['missed_students']}",
        f"  Avg recognition rate per session : {att_m['avg_recognition_rate']}%",
        f"  Precision (confidence >= 0.65)   : {att_m['precision_pct']}%",
        "",
        "─── CONFIDENCE SCORES ──────────────────────────────────────",
        f"  Average   : {att_m['avg_confidence']}",
        f"  Minimum   : {att_m['min_confidence']}",
        f"  Maximum   : {att_m['max_confidence']}",
        "",
        "─── LIVENESS DETECTION ─────────────────────────────────────",
        f"  Avg liveness (EAR) score         : {att_m['avg_liveness_score']}",
        f"  Unknown face detections          : {att_m['unknown_detections']}",
        "",
        "─── ATTENDANCE TIMING ──────────────────────────────────────",
        f"  Avg time to mark attendance      : {att_m['avg_time_to_mark_secs']}s",
        f"  Min time                         : {att_m['min_time_secs']}s",
        f"  Max time                         : {att_m['max_time_secs']}s",
        "",
        "─── CHEATING DETECTION — INCIDENTS ─────────────────────────",
        f"  Total incidents logged           : {inc_m['total_incidents']}",
        f"  Avg incidents per session        : {inc_m['avg_incidents_per_session']}",
        f"  HIGH severity                    : {inc_m['high_count']}",
        f"  MEDIUM severity                  : {inc_m['medium_count']}",
        f"  LOW severity                     : {inc_m['low_count']}",
        "",
        "─── INCIDENTS BY TYPE ──────────────────────────────────────",
    ]
    for evt, cnt in sorted(inc_m["by_type"].items(), key=lambda x: -x[1]):
        lines.append(f"  {evt:<35}: {cnt}")
    lines += ["", "─── MAX RISK SCORE PER STUDENT ─────────────────────────────"]
    for roll, score in sorted(inc_m["max_scores"].items(), key=lambda x: -x[1]):
        name = inc_m["by_student_name"].get(roll, roll)
        lines.append(f"  {roll} ({name:<20}): {score}")

    lines += [
        "",
        "─── CLASSIFICATION METRICS ─────────────────────────",
        f"  Precision : {cls_m['precision']}",
        f"  Recall    : {cls_m['recall']}",
        f"  F1 Score  : {cls_m['f1_score']}",
    ]

    lines += ["", "=" * 65]

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  [SAVED] {path}")


def write_session_breakdown(rows):
    path   = os.path.join(OUTPUT_DIR, "session_breakdown.txt")
    header = (f"{'Session':<14} {'Subject':<12} {'Status':<8} {'Duration':<10}"
              f"{'Present':<9} {'AvgConf':<9} {'Total':<7} {'HIGH':<6} {'MED':<6} {'LOW'}")
    sep    = "-" * len(header)
    lines  = ["=" * len(header), "  ISESS — SESSION BREAKDOWN",
              "=" * len(header), header, sep]
    for r in rows:
        lines.append(
            f"{r['session_id']:<14} {r['subject']:<12} {r['status']:<8} {r['duration']:<10}"
            f"{r['present']:<9} {r['avg_conf']:<9} {r['incidents']:<7} "
            f"{r['high']:<6} {r['medium']:<6} {r['low']}"
        )
    lines += [sep, ""]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  [SAVED] {path}")


# ════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════
def main():
    print("\n" + "=" * 65)
    print("  ISESS — Research Paper Results Generator")
    print("=" * 65)
    print(f"  Database : {DB_PATH}")
    print(f"  Output   : {OUTPUT_DIR}")
    print("=" * 65 + "\n")

    print("Loading data from database...")
    sessions, attendance, incidents, students, unknown = load_all()

    print(f"  Sessions   : {len(sessions)}")
    print(f"  Attendance : {len(attendance)}")
    print(f"  Incidents  : {len(incidents)}")
    print(f"  Students   : {len(students)}")
    print(f"  Unknown    : {len(unknown)}\n")

    if not sessions:
        print("ERROR: No sessions in database. Run main_attendance.py first.")
        return

    print("Computing metrics...")
    att_m  = attendance_metrics(sessions, attendance, students, unknown)
    inc_m  = incident_metrics(incidents, students)
    cls_m = classification_metrics(incidents, students)
    s_rows = session_breakdown(sessions, attendance, incidents)

    print("\nGenerating text reports...")
    write_metrics_summary(att_m, inc_m,cls_m)
    write_session_breakdown(s_rows)

    print("\nGenerating graphs...")
    plot_confidence_distribution(att_m["confidences"])
    plot_attendance_timing(att_m["timing_deltas"])
    plot_recognition_rate_per_session(att_m["per_session_rates"])
    plot_incident_timeline(incidents, sessions)
    plot_incidents_by_type(inc_m["by_type"])
    plot_incidents_by_severity(inc_m["by_severity"])
    plot_risk_scores(inc_m["max_scores"], inc_m["by_student_name"])
    plot_confusion_matrix(cls_m)

    print("\n" + "=" * 65)
    print(f"  ALL DONE — {os.path.basename(OUTPUT_DIR)}/ folder is ready")
    print("=" * 65)
    print(f"\n  KEY NUMBERS FOR YOUR PAPER:")
    print(f"  Recognition Rate  : {att_m['avg_recognition_rate']}%")
    print(f"  Avg Confidence    : {att_m['avg_confidence']}")
    print(f"  Avg Mark Time     : {att_m['avg_time_to_mark_secs']}s")
    print(f"  Total Incidents   : {inc_m['total_incidents']}")
    print(f"  HIGH Severity     : {inc_m['high_count']}")
    print(f"  Sessions Analysed : {att_m['total_sessions']}")
    print("\n  CLASSIFICATION METRICS:")
    print(f"  Precision         : {cls_m['precision']}")
    print(f"  Recall            : {cls_m['recall']}")
    print(f"  F1 Score          : {cls_m['f1_score']}")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()