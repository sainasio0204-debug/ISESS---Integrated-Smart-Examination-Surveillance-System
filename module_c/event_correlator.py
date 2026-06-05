"""
Event correlation module for ISESS - correlates camera coordinates with student identities.
Resolves pixel positions to seat numbers and student information using the seat map.
"""
import os
import sys
import logging
from typing import Tuple, Optional

import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import ENV_A_PORT
import db

logger = logging.getLogger(__name__)

# Import SeatMapper with try/except for module isolation
try:
    from module_c.seat_mapper import SeatMapper
except ImportError:
    SeatMapper = None


class EventCorrelator:
    """
    Event correlator that maps camera coordinates to student identities.
    Loads seat map from database or fetches from Env A REST API.
    """
    
    def __init__(self, session_id: str):
        """
        Initialize the event correlator for a session.
        
        Args:
            session_id: Exam session identifier
        """
        self.session_id = session_id
        self._seat_map: dict = {}  # {seat_no: {roll_no, name}}
        self._seat_mapper: Optional[SeatMapper] = None
        
        # Initialize seat mapper if available
        if SeatMapper is not None:
            self._seat_mapper = SeatMapper()
        
        self._load_seat_map()
    
    def _load_seat_map(self) -> None:
        """
        Load seat map using multiple strategies:
        1. Local database
        2. Env A REST API
        3. Graceful degradation
        """
        # Strategy 1: Load from local DB
        self._seat_map = db.get_seat_map(self.session_id)
        if self._seat_map:
            logger.info("Seat map loaded from DB: %d seats", len(self._seat_map))
            return
        
        # Strategy 2: Fetch from Env A REST API
        try:
            url = f"http://localhost:{ENV_A_PORT}/seat-map/{self.session_id}"
            resp = requests.get(url, timeout=3)
            if resp.status_code == 200:
                self._seat_map = resp.json()
                logger.info("Seat map fetched from Env A REST API: %d seats", 
                           len(self._seat_map))
                return
        except requests.exceptions.RequestException as e:
            logger.warning("Could not reach Env A REST API: %s", e)
        except Exception as e:
            logger.warning("Error fetching from Env A: %s", e)
        
        # Strategy 3: Graceful degradation
        logger.warning("No seat map available — incidents will use UNIDENTIFIED for unknown seats")
    
    def resolve(self, px: int, py: int, frame_w: int, frame_h: int) -> Tuple[str, str, str]:
        """
        Resolve a pixel coordinate to seat number and student identity.
        
        Args:
            px: X coordinate in pixels
            py: Y coordinate in pixels
            frame_w: Frame width in pixels
            frame_h: Frame height in pixels
            
        Returns:
            Tuple of (seat_no, roll_no, name)
        """
        # Find seat from pixel coordinate
        seat_no = None
        
        if self._seat_mapper:
            seat_no = self._seat_mapper.pixel_to_seat(px, py, frame_w, frame_h)
        
        # Handle unknown seat
        if seat_no is None:
            return ("UNKNOWN_ZONE", "UNIDENTIFIED", "Unknown")
        
        # Handle seat not in attendance map
        if seat_no not in self._seat_map:
            logger.warning("Seat %s occupied but not in attendance log — student not yet marked",
                          seat_no)
            return (seat_no, "UNIDENTIFIED", "Unknown")
        
        # Return student info
        entry = self._seat_map[seat_no]
        return (seat_no, entry.get("roll_no", "UNIDENTIFIED"), entry.get("name", "Unknown"))
    
    def seat_to_student(self, seat_no: str) -> Tuple[str, str]:
        """
        Get student information for a seat number.
        
        Args:
            seat_no: Seat number
            
        Returns:
            Tuple of (roll_no, name)
        """
        entry = self._seat_map.get(seat_no, {})
        return (entry.get("roll_no", "UNIDENTIFIED"), entry.get("name", "Unknown"))
    
    def refresh(self) -> None:
        """Reload the seat map from database/API."""
        self._load_seat_map()
        logger.info("Seat map refreshed")
    
    def get_seat_map(self) -> dict:
        """Get the current seat map."""
        return dict(self._seat_map)