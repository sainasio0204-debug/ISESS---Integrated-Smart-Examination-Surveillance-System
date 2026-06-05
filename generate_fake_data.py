import sqlite3
import random
import os
from datetime import datetime, timedelta

# 🔥 Dynamic DB selection (works with PowerShell)
DB_PATH = os.getenv("ISESS_DB", "isess.db")

NUM_STUDENTS = 30
NUM_SESSIONS = 5


def random_name():
    first = ["Aman", "Riya", "Karan", "Sneha", "Rahul", "Ananya", "Vikash"]
    last = ["Sharma", "Das", "Patel", "Singh", "Verma", "Nayak"]
    return random.choice(first) + " " + random.choice(last)


# -------------------------------
# STUDENTS
# -------------------------------
def generate_students(conn):
    cursor = conn.cursor()

    for i in range(NUM_STUDENTS):
        roll = f"ROLL{i:03}"
        name = random_name()

        cursor.execute("""
        INSERT OR IGNORE INTO students (roll_no, name)
        VALUES (?, ?)
        """, (roll, name))

    conn.commit()


# -------------------------------
# SESSIONS
# -------------------------------
def generate_sessions(conn):
    cursor = conn.cursor()
    base_time = datetime.now()

    sessions = []

    for i in range(NUM_SESSIONS):
        sid = f"SESSION_{i}"
        start = base_time + timedelta(days=i)
        end = start + timedelta(hours=2)

        cursor.execute("""
        INSERT OR IGNORE INTO sessions 
        (session_id, subject, start_time, end_time, status)
        VALUES (?, ?, ?, ?, ?)
        """, (sid, f"SUBJECT_{i}", start.isoformat(), end.isoformat(), "COMPLETED"))

        sessions.append((sid, start))

    conn.commit()
    return sessions


# -------------------------------
# ATTENDANCE
# -------------------------------
def generate_attendance(conn, sessions):
    cursor = conn.cursor()

    students = cursor.execute(
        "SELECT roll_no, name FROM students"
    ).fetchall()

    for sid, start_time in sessions:
        for roll, name in students:

            if random.random() < 0.9:  # 90% attendance
                time_in = start_time + timedelta(seconds=random.randint(5, 300))

                confidence = round(random.uniform(0.6, 0.98), 3)
                liveness = round(random.uniform(0.7, 1.0), 3)

                cursor.execute("""
                INSERT INTO attendance_log 
                (session_id, roll_no, name, time_in, match_confidence, liveness_score)
                VALUES (?, ?, ?, ?, ?, ?)
                """, (sid, roll, name, time_in.isoformat(), confidence, liveness))

    conn.commit()


# -------------------------------
# INCIDENTS
# -------------------------------
def generate_incidents(conn, sessions):
    cursor = conn.cursor()

    students = cursor.execute(
        "SELECT roll_no, name FROM students"
    ).fetchall()

    # 🔥 Improved event types with realistic weights
    event_types = [
        ("PHONE_DETECTED", "HIGH", 10, 0.25),
        ("HEAD_TURN_PATTERN", "HIGH", 8, 0.25),
        ("HEAD_TURN_LONG", "MEDIUM", 5, 0.30),
        ("HEAD_TURN_SHORT", "LOW", 3, 0.20),
    ]

    for sid, start_time in sessions:
        for roll, name in students:

            # 🔥 70% students show some suspicious behavior
            if random.random() < 0.7:

                # 🔥 More events per student
                num_events = random.randint(2, 8)

                total_score = 0

                for _ in range(num_events):

                    # 🔥 weighted random selection
                    r = random.random()
                    cumulative = 0

                    for evt, sev, score, prob in event_types:
                        cumulative += prob
                        if r <= cumulative:
                            break

                    total_score += score

                    timestamp = start_time + timedelta(
                        minutes=random.randint(2, 110)
                    )

                    seat_no = f"S{random.randint(1, 50)}"

                    cursor.execute("""
                    INSERT INTO incidents 
                    (session_id, roll_no, name, seat_no, event_type, severity, total_score, timestamp)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        sid,
                        roll,
                        name,
                        seat_no,
                        evt,
                        sev,
                        total_score,
                        timestamp.isoformat()
                    ))

    conn.commit()

# -------------------------------
# MAIN
# -------------------------------
def main():
    print(f"Generating fake dataset into: {DB_PATH}")

    conn = sqlite3.connect(DB_PATH)

    generate_students(conn)
    sessions = generate_sessions(conn)
    generate_attendance(conn, sessions)
    generate_incidents(conn, sessions)

    conn.close()

    print("✅ Done! Fake data inserted.")


if __name__ == "__main__":
    main()