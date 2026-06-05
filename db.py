"""
Database layer module for ISESS - handles all SQLite operations with parameterized queries.
Provides functions for student management, session handling, attendance, seat mapping, and incident logging.
"""
import sqlite3
import logging
from datetime import datetime
from typing import Optional
import uuid

from config import DB_PATH

logger = logging.getLogger(__name__)


def get_connection() -> sqlite3.Connection:
    """Create and return a database connection with row factory enabled."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Initialize all database tables if they do not exist."""
    conn = get_connection()
    cursor = conn.cursor()
    
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS students (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            roll_no TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            major TEXT,
            year INTEGER,
            starting_year INTEGER,
            email TEXT,
            phone TEXT,
            embedding_path TEXT,
            seat_no TEXT,
            enrolled_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            session_id TEXT PRIMARY KEY,
            subject TEXT NOT NULL,
            start_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            end_time TIMESTAMP,
            status TEXT DEFAULT 'ACTIVE'
        )
    """)
    
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS attendance_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            roll_no TEXT NOT NULL,
            name TEXT NOT NULL,
            seat_no TEXT,
            time_in TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            liveness_score REAL DEFAULT 0.0,
            match_confidence REAL DEFAULT 0.0,
            status TEXT DEFAULT 'PRESENT',
            session_id TEXT NOT NULL,
            FOREIGN KEY (session_id) REFERENCES sessions(session_id)
        )
    """)
    
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS seat_map (
            seat_no TEXT NOT NULL,
            roll_no TEXT NOT NULL,
            name TEXT NOT NULL,
            session_id TEXT NOT NULL,
            assigned_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (seat_no, session_id),
            FOREIGN KEY (session_id) REFERENCES sessions(session_id)
        )
    """)
    
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS incidents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            roll_no TEXT NOT NULL,
            name TEXT NOT NULL,
            seat_no TEXT NOT NULL,
            event_type TEXT NOT NULL,
            severity TEXT NOT NULL,
            score_delta INTEGER DEFAULT 0,
            total_score INTEGER DEFAULT 0,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            clip_path TEXT,
            session_id TEXT NOT NULL,
            FOREIGN KEY (session_id) REFERENCES sessions(session_id)
        )
    """)
    
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS unknown_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            frame_path TEXT,
            session_id TEXT
        )
    """)
    
    conn.commit()
    conn.close()
    logger.info("Database initialized successfully at %s", DB_PATH)


def create_session(subject: str) -> str:
    """Create a new exam session and return the generated session_id."""
    session_id = f"SES_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6].upper()}"
    
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO sessions (session_id, subject) VALUES (?, ?)",
        (session_id, subject)
    )
    conn.commit()
    conn.close()
    
    logger.info("Created session %s for subject: %s", session_id, subject)
    return session_id


def end_session(session_id: str) -> None:
    """End an active session by setting its status to ENDED and recording end_time."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "UPDATE sessions SET status = 'ENDED', end_time = ? WHERE session_id = ?",
        (datetime.now().isoformat(), session_id)
    )
    conn.commit()
    conn.close()
    logger.info("Session %s ended", session_id)


def get_active_session() -> Optional[dict]:
    """Return the latest ACTIVE session row as a dictionary, or None if no active session exists."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT * FROM sessions WHERE status = 'ACTIVE' ORDER BY start_time DESC LIMIT 1"
    )
    row = cursor.fetchone()
    conn.close()
    
    if row:
        return dict(row)
    return None


def add_student(roll_no: str, name: str, embedding_path: str, seat_no: Optional[str] = None,
                major: Optional[str] = None, year: Optional[int] = None,
                starting_year: Optional[int] = None, email: Optional[str] = None,
                phone: Optional[str] = None) -> None:
    """Insert or update a student record in the database."""
    conn = get_connection()
    cursor = conn.cursor()
    
    cursor.execute("SELECT id FROM students WHERE roll_no = ?", (roll_no,))
    existing = cursor.fetchone()
    
    if existing:
        cursor.execute("""
            UPDATE students SET name = ?, embedding_path = ?, seat_no = ?,
                major = ?, year = ?, starting_year = ?, email = ?, phone = ?
            WHERE roll_no = ?
        """, (name, embedding_path, seat_no, major, year, starting_year, email, phone, roll_no))
    else:
        cursor.execute("""
            INSERT INTO students (roll_no, name, embedding_path, seat_no, major, year, starting_year, email, phone)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (roll_no, name, embedding_path, seat_no, major, year, starting_year, email, phone))
    
    conn.commit()
    conn.close()
    logger.debug("Student %s (%s) saved to database", roll_no, name)


def get_student(roll_no: str) -> Optional[dict]:
    """Retrieve a student record by roll number, returning a dictionary or None."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM students WHERE roll_no = ?", (roll_no,))
    row = cursor.fetchone()
    conn.close()
    
    if row:
        return dict(row)
    return None


def add_attendance(roll_no: str, name: str, seat_no: str, session_id: str,
                   liveness_score: float = 0.0, match_confidence: float = 0.0) -> None:
    """Log an attendance entry for a student in a specific session."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO attendance_log (roll_no, name, seat_no, liveness_score, match_confidence, session_id)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (roll_no, name, seat_no, liveness_score, match_confidence, session_id))
    conn.commit()
    conn.close()
    logger.info("Attendance marked for %s (%s) in session %s", name, roll_no, session_id)


def get_attendance(session_id: str) -> list[dict]:
    """Retrieve all attendance records for a given session as a list of dictionaries."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT * FROM attendance_log WHERE session_id = ? ORDER BY time_in",
        (session_id,)
    )
    rows = cursor.fetchall()
    conn.close()
    
    return [dict(row) for row in rows]


def is_already_marked(roll_no: str, session_id: str) -> bool:
    """Check if a student has already been marked present in a session."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT id FROM attendance_log WHERE roll_no = ? AND session_id = ?",
        (roll_no, session_id)
    )
    row = cursor.fetchone()
    conn.close()
    
    return row is not None


def upsert_seat_map(seat_no: str, roll_no: str, name: str, session_id: str) -> None:
    """Insert or update a seat assignment in the seat_map table."""
    conn = get_connection()
    cursor = conn.cursor()
    
    cursor.execute("""
        INSERT INTO seat_map (seat_no, roll_no, name, session_id)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(seat_no, session_id) DO UPDATE SET
            roll_no = excluded.roll_no,
            name = excluded.name,
            assigned_at = CURRENT_TIMESTAMP
    """, (seat_no, roll_no, name, session_id))
    
    conn.commit()
    conn.close()
    logger.debug("Seat %s assigned to %s (%s) in session %s", seat_no, name, roll_no, session_id)


def get_seat_map(session_id: str) -> dict:
    """Return seat map for a session as {seat_no: {roll_no, name}}."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT seat_no, roll_no, name FROM seat_map WHERE session_id = ?",
        (session_id,)
    )
    rows = cursor.fetchall()
    conn.close()
    
    return {
        row["seat_no"]: {"roll_no": row["roll_no"], "name": row["name"]}
        for row in rows
    }


def add_incident(roll_no: str, name: str, seat_no: str, event_type: str,
                 severity: str, score_delta: int, total_score: int,
                 session_id: str, clip_path: Optional[str] = None) -> int:
    """Log an incident and return the generated incident ID."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO incidents (roll_no, name, seat_no, event_type, severity, score_delta, total_score, clip_path, session_id)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (roll_no, name, seat_no, event_type, severity, score_delta, total_score, clip_path, session_id))
    
    incident_id = cursor.lastrowid
    conn.commit()
    conn.close()
    
    logger.info("Incident #%d logged: %s by %s (%s) - severity %s",
                incident_id, event_type, name, roll_no, severity)
    return incident_id


def get_incidents(session_id: str) -> list[dict]:
    """Retrieve all incidents for a session as a list of dictionaries, newest first."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT * FROM incidents WHERE session_id = ? ORDER BY timestamp DESC",
        (session_id,)
    )
    rows = cursor.fetchall()
    conn.close()
    
    return [dict(row) for row in rows]


def get_student_score(roll_no: str, session_id: str) -> int:
    """Get the latest total score for a student in a session from the incidents table."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT total_score FROM incidents
        WHERE roll_no = ? AND session_id = ?
        ORDER BY timestamp DESC LIMIT 1
    """, (roll_no, session_id))
    row = cursor.fetchone()
    conn.close()
    
    if row:
        return row["total_score"]
    return 0


def log_unknown(session_id: str, frame_path: Optional[str] = None) -> None:
    """Log an unknown face detection event."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO unknown_log (session_id, frame_path) VALUES (?, ?)",
        (session_id, frame_path)
    )
    conn.commit()
    conn.close()
    logger.debug("Unknown face logged for session %s", session_id)