"""
Main entry point for ISESS Environment B - Monitoring System.
Initializes database, detects active session, and runs monitoring engine with dashboard and alert manager.
"""
import os
import sys
import logging
import argparse
import threading
import queue

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import LOG_FORMAT, LOG_LEVEL
import db
from module_b import MonitoringEngine
from module_c import SeatMapper, EventCorrelator
from module_d import run_server, set_current_session, set_alert_manager, AlertManager

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL),
    format=LOG_FORMAT
)
logger = logging.getLogger(__name__)


def print_banner():
    print("\n" + "=" * 60)
    print("  ISESS - Integrated Smart Examination Surveillance System")
    print("  Environment B: Monitoring System")
    print("=" * 60 + "\n")


def print_summary(session_id: str):
    print("\n" + "=" * 60)
    print("  INCIDENT SUMMARY")
    print("=" * 60)

    incidents = db.get_incidents(session_id)

    if not incidents:
        print("No incidents recorded.")
    else:
        severity_counts = {"HIGH": 0, "MEDIUM": 0, "LOW": 0, "NONE": 0}
        event_counts = {}

        for inc in incidents:
            sev = inc.get("severity", "NONE")
            if sev in severity_counts:
                severity_counts[sev] += 1
            evt = inc.get("event_type", "UNKNOWN")
            event_counts[evt] = event_counts.get(evt, 0) + 1

        print("\nTotal incidents: {}\n".format(len(incidents)))

        print("By Severity:")
        for sev, count in severity_counts.items():
            if count > 0:
                print("  {}: {}".format(sev, count))

        print("\nBy Event Type:")
        for evt, count in sorted(event_counts.items(), key=lambda x: -x[1]):
            print("  {}: {}".format(evt, count))

    print("\n" + "=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="ISESS Monitoring System - Environment B"
    )
    parser.add_argument(
        "--session",
        type=str,
        help="Session ID to monitor (auto-detects if not provided)"
    )
    parser.add_argument(
        "--no-dashboard",
        action="store_true",
        help="Run without the web dashboard"
    )
    parser.add_argument(
        "--calibration",
        type=int,
        default=None,
        help="Override calibration window in seconds (default: 240 from config)"
    )
    args = parser.parse_args()

    print_banner()

    # Override calibration seconds if provided
    if args.calibration is not None:
        import config as _cfg
        _cfg.CALIBRATION_SECONDS = args.calibration
        logger.info("Calibration window overridden to %d seconds", args.calibration)

    logger.info("Initializing database...")
    db.init_db()

    session_id = args.session

    if not session_id:
        active_session = db.get_active_session()
        if active_session:
            session_id = active_session["session_id"]
            logger.info("Auto-detected active session: %s", session_id)
        else:
            print("Error: No active session found.")
            print("Please start Env A first or provide --session argument.")
            sys.exit(1)

    session = db.get_active_session()
    if not session or session.get("session_id") != session_id:
        logger.warning("Session %s not found or not active", session_id)

    print("\n" + "=" * 60)
    print("  Monitoring Session: {}".format(session_id))
    if session:
        print("  Subject: {}".format(session.get("subject", "N/A")))
    print("=" * 60 + "\n")

    event_queue = queue.Queue(maxsize=100)

    seat_mapper = SeatMapper()
    event_correlator = EventCorrelator(session_id)

    monitoring_engine = MonitoringEngine(session_id, event_queue)
    monitoring_engine.set_seat_mapper(seat_mapper)
    monitoring_engine.set_event_correlator(event_correlator)

    alert_manager = AlertManager(event_queue)

    set_current_session(session_id)
    set_alert_manager(alert_manager)

    threads = []

    alert_thread = threading.Thread(target=alert_manager.run, daemon=True)
    threads.append(alert_thread)

    if not args.no_dashboard:
        dashboard_thread = threading.Thread(target=run_server, daemon=True)
        threads.append(dashboard_thread)

    for thread in threads:
        thread.start()

    logger.info("All subsystems started")

    try:
        monitoring_engine.run()
    except KeyboardInterrupt:
        print("\n\nShutting down...")
    except Exception as e:
        logger.error("Monitoring engine error: %s", e)
    finally:
        monitoring_engine.stop()
        alert_manager.stop()
        print_summary(session_id)
        logger.info("Monitoring stopped")


if __name__ == "__main__":
    main()