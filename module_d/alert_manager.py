"""
Alert manager module for ISESS - handles incident alerts and notifications.
Processes incidents from queue and sends email/Firebase notifications for high-severity events.
"""
import os
import sys
import logging
import queue
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    SENDGRID_API_KEY, ALERT_EMAIL_FROM, ALERT_EMAIL_TO,
    FIREBASE_DATABASE_URL, SERVICE_ACCOUNT_KEY,
    MAX_ALERT_HISTORY
)

logger = logging.getLogger(__name__)


class AlertManager:
    """
    Alert manager that processes incidents and sends notifications.
    Maintains alert history and integrates with SendGrid and Firebase.
    """
    
    def __init__(self, event_queue: queue.Queue):
        """
        Initialize the alert manager.
        
        Args:
            event_queue: Queue to receive incident events from monitoring engine
        """
        self.event_queue = event_queue
        self.dashboard = None
        self._alert_history: list = []
        self._running = False
        
        # Firebase app reference
        self._firebase_app = None
        self._firebase_db = None
        self._init_firebase()
        
        logger.info("AlertManager initialized")
    
    def _init_firebase(self) -> None:
        """Initialize Firebase Admin SDK if credentials are available."""
        if not FIREBASE_DATABASE_URL:
            logger.debug("Firebase database URL not configured")
            return
        
        # Check for service account key
        key_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            SERVICE_ACCOUNT_KEY
        )
        
        if not os.path.exists(key_path):
            logger.debug("Firebase service account key not found: %s", key_path)
            return
        
        try:
            import firebase_admin
            from firebase_admin import credentials, db
            
            # Check if already initialized
            if not firebase_admin._apps:
                cred = credentials.Certificate(key_path)
                self._firebase_app = firebase_admin.initialize_app(
                    cred,
                    {'databaseURL': FIREBASE_DATABASE_URL}
                )
            
            self._firebase_db = db
            logger.info("Firebase initialized successfully")
            
        except ImportError:
            logger.debug("firebase-admin not installed")
        except Exception as e:
            logger.warning("Failed to initialize Firebase: %s", e)
    
    def run(self) -> None:
        """Main run loop - process events from queue."""
        self._running = True
        
        logger.info("AlertManager started")
        
        while self._running:
            try:
                event = self.event_queue.get(timeout=1.0)
                self._handle(event)
            except queue.Empty:
                continue
            except Exception as e:
                logger.error("Error in AlertManager loop: %s", e)
        
        logger.info("AlertManager stopped")
    
    def _handle(self, event: dict) -> None:
        """
        Handle an incident event.
        
        Args:
            event: Incident event dictionary
        """
        # Add to history
        self._alert_history.append(event)
        
        # Trim history if needed
        if len(self._alert_history) > MAX_ALERT_HISTORY:
            self._alert_history.pop(0)
        
        severity = event.get("severity", "LOW")
        
        # Only send notifications for HIGH severity
        if severity == "HIGH":
            self._send_email(event)
            self._send_firebase(event)
        
        logger.debug("Processed incident: %s - %s", 
                    event.get("incident_id"), severity)
    
    def _send_email(self, event: dict) -> None:
        """
        Send email alert via SendGrid for high-severity incidents.
        
        Args:
            event: Incident event dictionary
        """
        if not SENDGRID_API_KEY:
            return
        
        if not ALERT_EMAIL_FROM or not ALERT_EMAIL_TO:
            logger.debug("Email sender/recipient not configured")
            return
        
        try:
            import sendgrid
            from sendgrid.helpers.mail import Mail
            
            sg = sendgrid.SendGridAPIClient(api_key=SENDGRID_API_KEY)
            
            subject = f"[ISESS HIGH ALERT] {event.get('name', 'Unknown')} — {event.get('event_type', 'Unknown')}"
            
            body = f"""
ISESS High Severity Alert

Student: {event.get('name', 'Unknown')} ({event.get('roll_no', 'N/A')})
Seat: {event.get('seat_no', 'N/A')}
Event: {event.get('event_type', 'Unknown')}
Total Score: {event.get('total_score', 0)}
Timestamp: {event.get('timestamp', 'N/A')}
Session: {event.get('session_id', 'N/A')}

Please take appropriate action.

---
ISESS - Integrated Smart Examination Surveillance System
"""
            
            message = Mail(
                from_email=ALERT_EMAIL_FROM,
                to_emails=ALERT_EMAIL_TO,
                subject=subject,
                plain_text_content=body
            )
            
            response = sg.send(message)
            logger.info("Email alert sent for incident %s", event.get("incident_id"))
            
        except ImportError:
            logger.debug("sendgrid not installed")
        except Exception as e:
            logger.warning("Failed to send email alert: %s", e)
    
    def _send_firebase(self, event: dict) -> None:
        """
        Push incident to Firebase Realtime Database.
        
        Args:
            event: Incident event dictionary
        """
        if not self._firebase_db:
            return
        
        try:
            session_id = event.get("session_id", "unknown")
            incident_id = event.get("incident_id", "unknown")
            
            ref = self._firebase_db.reference(
                f"incidents/{session_id}/{incident_id}"
            )
            
            ref.set(event)
            logger.debug("Incident pushed to Firebase: %s", incident_id)
            
        except Exception as e:
            logger.warning("Failed to push to Firebase: %s", e)
    
    def stop(self) -> None:
        """Stop the alert manager."""
        self._running = False
    
    def get_history(self) -> list:
        """Get the alert history."""
        return list(self._alert_history)
    
    def clear_history(self) -> None:
        """Clear the alert history."""
        self._alert_history.clear()