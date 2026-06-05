"""
Seat calibration script for ISESS - interactive tool for defining seat zones.
Opens camera and allows user to define seat boundaries for the monitoring system.
"""
import os
import sys

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from module_c import SeatMapper


def print_instructions():
    """Print calibration instructions."""
    print("\n" + "=" * 60)
    print("  ISESS - Seat Zone Calibration")
    print("=" * 60)
    print("""
  This tool helps you define seat zones for the monitoring system.

  Instructions:
  1. Click top-left corner, then bottom-right corner of each seat.
  2. Enter seat label when prompted (e.g. A1, A2, B1).
  3. Press 's' to save all zones, 'r' to redo last zone, 'q' to quit.

  Tips:
  - Make sure the camera view covers all seats
  - Define zones in a grid pattern for best results
  - Seat labels should match those in seat_assignments.csv

  Camera will open shortly...
""")


def main():
    """Main calibration function."""
    print_instructions()
    
    # Create seat mapper and run calibration
    mapper = SeatMapper()
    mapper.calibrate()
    
    print("\nCalibration complete.\n")


if __name__ == "__main__":
    main()