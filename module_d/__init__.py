"""
Module D - Dashboard System for ISESS.
Provides real-time web dashboard for invigilators with incident visualization and alert management.
"""
from .dashboard import app, socketio, run_server, set_current_session, set_alert_manager
from .alert_manager import AlertManager

__all__ = [
    "app",
    "socketio",
    "run_server",
    "set_current_session",
    "set_alert_manager",
    "AlertManager",
]