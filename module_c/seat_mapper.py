"""
Seat mapping module for ISESS - maps students to seats and converts between pixel coordinates and seat zones.
Manages seat assignments from CSV and provides calibration tools for defining seat zones.
"""
import os
import sys
import json
import logging
from typing import Optional, Tuple
import csv

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    SEAT_CSV_PATH, SEAT_ZONES_PATH, CAM_02_URL, CAM_FALLBACK_INDEX,
    CAM_RETRY_COUNT, CAM_RETRY_DELAY
)

logger = logging.getLogger(__name__)


class SeatMapper:
    """
    Seat mapper that loads seat assignments and zones, provides coordinate-to-seat mapping,
    and includes a calibration tool for defining seat zones interactively.
    """

    def __init__(self):
        """Initialize the seat mapper by loading CSV assignments and JSON zones."""
        self._map: dict[str, str] = {}       # roll_no -> seat_no
        self._name_map: dict[str, str] = {}  # roll_no -> name
        self._zones: dict[str, list] = {}    # seat_no -> [x_rel, y_rel, w_rel, h_rel]

        self._load_assignments()
        self._load_zones()

    def _load_assignments(self) -> None:
        """Load seat assignments from CSV file."""
        if not os.path.exists(SEAT_CSV_PATH):
            logger.warning("Seat assignments CSV not found: %s", SEAT_CSV_PATH)
            return

        try:
            with open(SEAT_CSV_PATH, 'r', newline='', encoding='utf-8-sig') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    roll_no = str(row.get('roll_no', '')).strip()
                    name = str(row.get('name', '')).strip()
                    seat_no = str(row.get('seat_no', '')).strip()

                    if roll_no and seat_no:
                        self._map[roll_no] = seat_no
                        self._name_map[roll_no] = name
                        logger.debug("Loaded assignment: %s -> %s (%s)",
                                    roll_no, seat_no, name)

            logger.info("Loaded %d seat assignments from CSV", len(self._map))

        except Exception as e:
            logger.error("Failed to load seat assignments: %s", e)


    def _load_zones(self) -> None:
        """Load seat zones from JSON file."""
        if not os.path.exists(SEAT_ZONES_PATH):
            logger.warning("Seat zones JSON not found: %s", SEAT_ZONES_PATH)
            return

        try:
            with open(SEAT_ZONES_PATH, 'r', encoding='utf-8') as f:
                self._zones = json.load(f)

            logger.info("Loaded %d seat zones from JSON", len(self._zones))

        except Exception as e:
            logger.error("Failed to load seat zones: %s", e)

    #def assign(self, roll_no: str) -> str:
        """
        Get the seat number for a student.

        Args:
            roll_no: Student roll number

        Returns:
            Seat number or "UNASSIGNED" if not found
        """
        #return self._map.get(roll_no, "UNASSIGNED")

    def assign(self, roll_no: str) -> str:
        roll_no = str(roll_no).strip()
        return self._map.get(roll_no, "UNASSIGNED")

    def get_name(self, roll_no: str) -> str:
        """
        Get the name for a student roll number.

        Args:
            roll_no: Student roll number

        Returns:
            Student name or empty string if not found
        """
        return self._name_map.get(roll_no, "")

    def get_zone_pixels(self, seat_no: str, frame_w: int, frame_h: int) -> Tuple[int, int, int, int]:
        """
        Convert relative zone coordinates to pixel bounding box.

        Args:
            seat_no: Seat number
            frame_w: Frame width in pixels
            frame_h: Frame height in pixels

        Returns:
            Tuple of (x, y, w, h) in pixels, or (0, 0, 0, 0) if seat not found
        """
        if seat_no not in self._zones:
            return (0, 0, 0, 0)

        zone = self._zones[seat_no]
        x_rel, y_rel, w_rel, h_rel = zone

        x = int(x_rel * frame_w)
        y = int(y_rel * frame_h)
        w = int(w_rel * frame_w)
        h = int(h_rel * frame_h)

        return (x, y, w, h)

    def pixel_to_seat(self, px: int, py: int, frame_w: int, frame_h: int) -> Optional[str]:
        """
        Find which seat zone a pixel point falls inside.

        Args:
            px: X coordinate in pixels
            py: Y coordinate in pixels
            frame_w: Frame width in pixels
            frame_h: Frame height in pixels

        Returns:
            Seat number or None if point is outside all zones
        """
        # Convert pixel to relative coordinates
        x_rel = px / frame_w
        y_rel = py / frame_h

        # Check each zone
        for seat_no, zone in self._zones.items():
            zx, zy, zw, zh = zone

            # Check if point is inside zone
            if (zx <= x_rel <= zx + zw) and (zy <= y_rel <= zy + zh):
                return seat_no

        return None

    def calibrate(self) -> None:
        """
        Interactive calibration tool for defining seat zones.
        Opens camera, allows user to define zones by clicking corners,
        and saves zones to JSON file.
        """
        print("\n" + "="*60)
        print("ISESS Seat Zone Calibration")
        print("="*60)
        print("Click top-left corner, then bottom-right corner of each seat.")
        print("Enter seat label when prompted (e.g. A1, A2, B1).")
        print("Press 's' to save all zones, 'r' to redo last zone, 'q' to quit.")
        print("="*60 + "\n")

        # Open camera
        cap = None
        # Try IP camera first, then local webcam fallback
        sources = []
        if CAM_02_URL:
            sources.append(("IP stream", CAM_02_URL))
        sources.append(("local webcam", CAM_FALLBACK_INDEX))

        for attempt in range(1, CAM_RETRY_COUNT + 1):
            for source_label, source in sources:
                logger.info("Attempting to open camera for calibration via %s (attempt %d/%d)",
                            source_label, attempt, CAM_RETRY_COUNT)
                try:
                    cap = cv2.VideoCapture(source)
                    if cap.isOpened():
                        for _ in range(5):
                            cap.grab()
                        ret, _ = cap.read()
                        if ret:
                            break
                    cap.release()
                    cap = None
                except Exception:
                    cap = None
            else:
                if attempt < CAM_RETRY_COUNT:
                    time.sleep(CAM_RETRY_DELAY)
                continue
            break
        
        if cap is None or not cap.isOpened():
            logger.error("Could not open camera for calibration")
            print("Error: Could not open camera. Please check camera connection.")
            return
        
        zones: dict[str, list] = {}
        current_points: list = []
        temp_zones: list = []  # List of (seat_no, zone) for display
        
        def mouse_callback(event, x, y, flags, param):
            nonlocal current_points
            if event == cv2.EVENT_LBUTTONDOWN:
                current_points.append((x, y))
                if len(current_points) == 2:
                    # Two points define a zone
                    x1, y1 = current_points[0]
                    x2, y2 = current_points[1]
                    
                    # Get frame dimensions for relative coordinates
                    ret, frame = cap.read()
                    if ret:
                        h, w = frame.shape[:2]
                        
                        # Calculate relative zone
                        x_rel = min(x1, x2) / w
                        y_rel = min(y1, y2) / h
                        w_rel = abs(x2 - x1) / w
                        h_rel = abs(y2 - y1) / h
                        
                        # Prompt for seat label
                        print(f"\nZone defined: ({x1}, {y1}) to ({x2}, {y2})")
                        seat_no = input("Enter seat label (e.g. A1, B2): ").strip().upper()
                        
                        if seat_no:
                            zones[seat_no] = [x_rel, y_rel, w_rel, h_rel]
                            temp_zones.append((seat_no, [x1, y1, abs(x2-x1), abs(y2-y1)]))
                            print(f"Zone '{seat_no}' added. Total zones: {len(zones)}")
                    
                    current_points = []
        
        cv2.namedWindow("Calibration")
        cv2.setMouseCallback("Calibration", mouse_callback)
        
        import time
        
        while True:
            ret, frame = cap.read()
            if not ret:
                continue
            
            # Draw current points
            for pt in current_points:
                cv2.circle(frame, pt, 5, (0, 255, 0), -1)
            
            # Draw defined zones
            for seat_no, zone in temp_zones:
                x, y, w, h = zone
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(frame, seat_no, (x + 5, y + 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            
            cv2.imshow("Calibration", frame)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('s') and zones:
                # Save zones to JSON
                os.makedirs(os.path.dirname(SEAT_ZONES_PATH), exist_ok=True)
                with open(SEAT_ZONES_PATH, 'w', encoding='utf-8') as f:
                    json.dump(zones, f, indent=2)
                print(f"\nSaved {len(zones)} seat zones to {SEAT_ZONES_PATH}")
                break
            
            elif key == ord('r') and temp_zones:
                # Redo last zone
                removed_seat, _ = temp_zones.pop()
                del zones[removed_seat]
                print(f"Removed zone '{removed_seat}'. Total zones: {len(zones)}")
            
            elif key == ord('q'):
                print("\nCalibration cancelled. No zones saved.")
                break
        
        cap.release()
        cv2.destroyAllWindows()
    
    def get_all_seats(self) -> list[str]:
        """Get list of all seat numbers from zones."""
        return list(self._zones.keys())
    
    def get_all_assignments(self) -> dict[str, str]:
        """Get all roll_no to seat_no mappings."""
        return dict(self._map)


# Import time for calibration delays
import time