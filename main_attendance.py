"""
Main entry point for ISESS Environment A - Attendance System.
Initializes database, creates exam session, and runs the attendance engine at exam entry door.
"""
import os
import sys
import logging
import argparse

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import LOG_FORMAT, LOG_LEVEL
import db
from module_a import AttendanceEngine

# Configure logging
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL),
    format=LOG_FORMAT
)
logger = logging.getLogger(__name__)


def print_banner():
    """Print startup banner."""
    print("\n" + "=" * 60)
    print("  ISESS - Integrated Smart Examination Surveillance System")
    print("  Environment A: Attendance System")
    print("=" * 60 + "\n")


def print_summary(session_id: str):
    """Print attendance summary for the session."""
    print("\n" + "=" * 60)
    print("  ATTENDANCE SUMMARY")
    print("=" * 60)
    
    attendance = db.get_attendance(session_id)
    
    if not attendance:
        print("No students marked present.")
    else:
        print(f"\nTotal students present: {len(attendance)}\n")
        print(f"{'Roll No':<12} {'Name':<25} {'Seat':<8} {'Time In':<12} {'Confidence':<10}")
        print("-" * 70)
        
        for entry in attendance:
            print(f"{entry['roll_no']:<12} {entry['name']:<25} {entry['seat_no']:<8} "
                  f"{entry['time_in'][:16] if entry['time_in'] else 'N/A':<12} "
                  f"{entry['match_confidence']:.2f}")
    
    print("\n" + "=" * 60)


def main():
    """Main entry point for attendance system."""
    parser = argparse.ArgumentParser(
        description="ISESS Attendance System - Environment A"
    )
    parser.add_argument(
        "--subject",
        type=str,
        help="Exam subject name (will prompt if not provided)"
    )
    args = parser.parse_args()
    
    print_banner()
    
    # Initialize database
    logger.info("Initializing database...")
    db.init_db()
    
    # Get exam subject
    if args.subject:
        subject = args.subject
    else:
        subject = input("Enter exam subject name: ").strip()
        if not subject:
            subject = "Exam"
    
    # Create session
    session_id = db.create_session(subject)
    
    print(f"\n{'='*60}")
    print(f"  Session ID: {session_id}")
    print(f"  Subject: {subject}")
    print("  — share this ID with Env B operator")
    print(f"{'='*60}\n")
    
    # Create and run attendance engine
    try:
        engine = AttendanceEngine(session_id)
        engine.run()
    except KeyboardInterrupt:
        print("\n\nShutting down...")
    except Exception as e:
        logger.error("Attendance engine error: %s", e)
    finally:
        print_summary(session_id)
        db.end_session(session_id)
        logger.info("Session ended: %s", session_id)


if __name__ == "__main__":
    main()