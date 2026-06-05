"""
Dashboard module for ISESS - Flask-SocketIO web server for real-time invigilator dashboard.
Serves HTML interface and provides REST and WebSocket APIs for incident streaming.
"""
import os
import sys
import logging
from datetime import datetime
from typing import Optional

from flask import Flask, render_template, jsonify, request
from flask_socketio import SocketIO, emit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DASHBOARD_HOST, DASHBOARD_PORT
import db

logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(
    __name__,
    template_folder=os.path.join(os.path.dirname(__file__), 'templates')
)
app.config['SECRET_KEY'] = 'isess-secret-key-change-in-production'

# Initialize SocketIO
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

# Module-level state
_current_session_id: Optional[str] = None
_alert_manager = None


def set_current_session(sid: str) -> None:
    """Set the current session ID for the dashboard."""
    global _current_session_id
    _current_session_id = sid
    logger.info("Dashboard session set to: %s", sid)


def set_alert_manager(am) -> None:
    """Set the alert manager instance."""
    global _alert_manager
    _alert_manager = am


@app.route("/")
def index():
    """Render the main dashboard page."""
    session_id = _current_session_id
    subject = ""
    
    if session_id:
        session = db.get_active_session()
        if session:
            subject = session.get("subject", "")
    
    return render_template(
        "index.html",
        session_id=session_id or "NO_SESSION",
        subject=subject
    )


@app.route("/api/incident", methods=["POST"])
def receive_incident():
    """
    Receive incident from monitoring engine and broadcast via Socket.IO.
    
    Expected JSON body:
    {
        "incident_id": int,
        "roll_no": str,
        "name": str,
        "seat_no": str,
        "event_type": str,
        "severity": str,
        "total_score": int,
        "timestamp": str,
        "session_id": str
    }
    """
    try:
        payload = request.get_json()
        
        if not payload:
            return jsonify({"status": "error", "message": "No JSON payload"}), 400
        
        # Broadcast to all connected clients
        socketio.emit("incident_update", payload, broadcast=True)
        
        logger.debug("Incident received and broadcast: %s", payload.get("incident_id"))
        
        return jsonify({"status": "ok"})
    
    except Exception as e:
        logger.error("Error processing incident: %s", e)
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/session/<session_id>/incidents")
def get_incidents(session_id):
    """Get all incidents for a session."""
    incidents = db.get_incidents(session_id)
    return jsonify(incidents)


@app.route("/api/session/<session_id>/attendance")
def get_attendance(session_id):
    """Get all attendance records for a session."""
    attendance = db.get_attendance(session_id)
    return jsonify(attendance)


@app.route("/api/session/<session_id>/seat-map")
def get_seat_map(session_id):
    """Get the seat map for a session."""
    seat_map = db.get_seat_map(session_id)
    return jsonify(seat_map)


@app.route("/api/session/<session_id>/stats")
def get_session_stats(session_id):
    """Get summary statistics for a session."""
    attendance = db.get_attendance(session_id)
    incidents = db.get_incidents(session_id)
    
    severity_counts = {"HIGH": 0, "MEDIUM": 0, "LOW": 0, "NONE": 0}
    for inc in incidents:
        sev = inc.get("severity", "NONE")
        if sev in severity_counts:
            severity_counts[sev] += 1
    
    return jsonify({
        "total_students": len(attendance),
        "total_incidents": len(incidents),
        "severity_counts": severity_counts
    })


@socketio.on("connect")
def on_connect():
    """Handle client connection - send initial data."""
    logger.info("Client connected: %s", request.sid)
    
    # Send current session info
    if _current_session_id:
        emit("session_info", {
            "session_id": _current_session_id,
            "connected": True
        })
        
        # Send last 50 incidents
        incidents = db.get_incidents(_current_session_id)[:50]
        emit("initial_incidents", incidents)


@socketio.on("disconnect")
def on_disconnect():
    """Handle client disconnection."""
    logger.info("Client disconnected: %s", request.sid)


@socketio.on("request_refresh")
def on_request_refresh():
    """Handle refresh request from client."""
    if _current_session_id:
        incidents = db.get_incidents(_current_session_id)[:50]
        attendance = db.get_attendance(_current_session_id)
        seat_map = db.get_seat_map(_current_session_id)
        
        emit("refresh_data", {
            "incidents": incidents,
            "attendance": attendance,
            "seat_map": seat_map
        })


def run_server() -> None:
    """Run the Flask-SocketIO server."""
    logger.info("Starting dashboard server on %s:%d", DASHBOARD_HOST, DASHBOARD_PORT)
    socketio.run(
        app,
        host=DASHBOARD_HOST,
        port=DASHBOARD_PORT,
        use_reloader=False,
        log_output=False
    )


if __name__ == "__main__":
    run_server()