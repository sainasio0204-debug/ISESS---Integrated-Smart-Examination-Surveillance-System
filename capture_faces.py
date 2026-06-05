"""
capture_faces.py
----------------
Student face capture script for ISESS.
Captures face images for enrollment into the attendance system.

Uses IP Webcam app on phone as camera source.
Set IP_CAM_URL in .env file before running.

Captures images in 5 poses automatically:
  - Front (straight)
  - Slight left turn
  - Slight right turn
  - Looking slightly up
  - Looking slightly down

Each pose captures 20 images = 100 total per student.

Usage:
  conda activate isess_a
  python capture_faces.py

Requirements:
  - IP Webcam app running on phone
  - Phone and laptop on same WiFi
  - IP_CAM_URL set correctly in .env file
"""

import cv2
import os
import pickle
import time
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv
load_dotenv()

from config import (
    IMAGES_DIR, EMBEDDINGS_DIR,
    CAM_RETRY_COUNT, CAM_RETRY_DELAY
)
import db

# ── IP CAMERA URL ────────────────────────────────────────────────
# Reads from .env file — set IP_CAM_URL=http://YOUR_PHONE_IP:8080/video
import os as _os
IP_CAM_URL = _os.getenv("IP_CAM_URL", "http://10.20.76.18:8080/video")
# ────────────────────────────────────────────────────────────────


# ── CONFIG ──────────────────────────────────────────────────────
IMAGES_PER_POSE = 20       # 20 images × 5 poses = 100 total
CAPTURE_DELAY   = 0.08     # seconds between auto-captures
MIN_FACE_SIZE   = 80       # minimum face pixel size to accept

# 5 poses with on-screen instructions and overlay colors
POSES = [
    {
        "name":        "front",
        "instruction": "Look STRAIGHT at the camera",
        "sub":         "Keep head level, neutral expression",
        "color":       (0, 255, 0),      # green
    },
    {
        "name":        "left",
        "instruction": "Turn head SLIGHTLY LEFT",
        "sub":         "About 20-30 degrees, not full side profile",
        "color":       (0, 255, 255),    # yellow
    },
    {
        "name":        "right",
        "instruction": "Turn head SLIGHTLY RIGHT",
        "sub":         "About 20-30 degrees, not full side profile",
        "color":       (255, 255, 0),    # cyan
    },
    {
        "name":        "up",
        "instruction": "Tilt head SLIGHTLY UP",
        "sub":         "Chin up a little, still looking at camera",
        "color":       (255, 128, 0),    # orange
    },
    {
        "name":        "down",
        "instruction": "Tilt head SLIGHTLY DOWN",
        "sub":         "Chin down a little, eyes still visible",
        "color":       (180, 0, 255),    # purple
    },
]
# ────────────────────────────────────────────────────────────────


def open_camera() -> cv2.VideoCapture:
    """
    Connect to IP camera with retry logic.
    URL is read from .env file via IP_CAM_URL variable.
    """
    print(f"\n  Connecting to IP camera...")
    print(f"  URL: {IP_CAM_URL}")
    print(f"  Make sure IP Webcam app is running on your phone.\n")

    for attempt in range(1, CAM_RETRY_COUNT + 1):
        print(f"  Attempt {attempt}/{CAM_RETRY_COUNT}...")
        cap = cv2.VideoCapture(IP_CAM_URL)

        if cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None:
                print(f"  Connected successfully!")
                return cap

        cap.release()

        if attempt < CAM_RETRY_COUNT:
            print(f"  Failed. Retrying in {CAM_RETRY_DELAY}s...")
            time.sleep(CAM_RETRY_DELAY)

    raise RuntimeError(
        f"\n  Could not connect to IP camera at: {IP_CAM_URL}\n\n"
        "  Checklist:\n"
        "  1. Is IP Webcam app running on your phone?\n"
        "  2. Are phone and laptop on the SAME WiFi network?\n"
        "  3. Does the IP in .env match what the app shows?\n"
        "  4. Try opening this URL in your browser first:\n"
        f"     {IP_CAM_URL}\n"
        "     You should see live video in the browser.\n"
    )


def detect_face(frame, classifier):
    """
    Detect the largest face in frame using Haar cascade.

    Args:
        frame: BGR image from camera
        classifier: cv2.CascadeClassifier instance

    Returns:
        (x, y, w, h) tuple of largest face, or None if no face found
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = classifier.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5,
        minSize=(MIN_FACE_SIZE, MIN_FACE_SIZE)
    )

    if len(faces) == 0:
        return None

    # Return the largest detected face by area
    largest = max(faces, key=lambda f: f[2] * f[3])
    return tuple(largest)


def draw_overlay(frame, pose, pose_num, total_poses, captured, total):
    """
    Draw instruction text, pose info, and progress bar on frame.

    Args:
        frame: BGR image to draw on (modified in place)
        pose: Current pose dict with name, instruction, sub, color
        pose_num: Current pose number (1-based)
        total_poses: Total number of poses
        captured: Total images captured so far
        total: Total images to capture
    """
    h, w = frame.shape[:2]
    color = pose["color"]

    # Semi-transparent top bar background
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 100), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    # Main instruction text
    cv2.putText(frame,
                pose["instruction"],
                (10, 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2)

    # Sub instruction (smaller)
    cv2.putText(frame,
                pose["sub"],
                (10, 68),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    # Pose counter top right
    cv2.putText(frame,
                f"Pose {pose_num}/{total_poses}",
                (w - 130, 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # Progress bar at bottom
    bar_filled = int((captured / max(total, 1)) * w)
    cv2.rectangle(frame, (0, h - 22), (w, h), (30, 30, 30), -1)
    cv2.rectangle(frame, (0, h - 22), (bar_filled, h), color, -1)

    # Progress text centered on bar
    progress_text = f"{captured}/{total} images captured"
    text_size = cv2.getTextSize(progress_text,
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0]
    text_x = (w - text_size[0]) // 2
    cv2.putText(frame,
                progress_text,
                (text_x, h - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)


def draw_waiting_screen(frame, pose, pose_num, total_poses):
    """
    Draw the waiting screen shown before each pose starts.
    User must press SPACE to begin capturing.
    """
    h, w = frame.shape[:2]
    color = pose["color"]

    # Draw standard overlay first
    draw_overlay(frame, pose, pose_num, total_poses, 0, IMAGES_PER_POSE)

    # Semi-transparent center panel
    panel_y1, panel_y2 = h // 2 - 60, h // 2 + 60
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, panel_y1), (w, panel_y2), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    # Instructions
    cv2.putText(frame,
                "Get into position, then press",
                (w // 2 - 190, h // 2 - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)

    cv2.putText(frame,
                "SPACE to start capturing",
                (w // 2 - 175, h // 2 + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2)


def save_embedding(roll_no: str, name: str, image_paths: list) -> int:
    """
    Generate face encodings from all captured images and save as .pkl file.
    Averages encodings from all images for better accuracy.

    Args:
        roll_no: Student roll number (used as filename)
        name: Student full name
        image_paths: List of paths to captured face images

    Returns:
        Number of images successfully encoded (0 = failure)
    """
    try:
        import face_recognition
        import numpy as np
    except ImportError:
        print("\n  ERROR: face_recognition not installed.")
        print("  Make sure you are running in isess_a environment.")
        return 0

    os.makedirs(EMBEDDINGS_DIR, exist_ok=True)

    encodings = []
    failed    = 0

    print(f"\n  Generating encodings from {len(image_paths)} images...")
    print("  This may take 1-2 minutes...\n")

    for i, path in enumerate(image_paths):
        img = cv2.imread(path)
        if img is None:
            failed += 1
            continue

        # Convert BGR (OpenCV) to RGB (face_recognition requirement)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Detect face locations for precise encoding
        locations = face_recognition.face_locations(rgb, model="hog")
        if not locations:
            failed += 1
            continue

        encs = face_recognition.face_encodings(rgb, locations)
        if encs:
            encodings.append(encs[0])

        # Progress indicator
        done = i + 1
        bar  = int((done / len(image_paths)) * 30)
        print(f"  [{'█' * bar}{'░' * (30 - bar)}] {done}/{len(image_paths)}",
              end="\r")

    print()  # newline after progress bar

    success = len(encodings)

    if success == 0:
        print("\n  ERROR: Could not encode any images.")
        print("  Possible reasons:")
        print("  - Face not clearly visible in photos")
        print("  - Images too dark or blurry")
        print("  - Face too small in frame")
        return 0

    if failed > 0:
        print(f"  Note: {failed} images skipped (no face detected)")

    # Average all encodings — more robust than using single image
    avg_encoding = np.mean(encodings, axis=0)

    # Save as .pkl — format expected by module_a/face_recognizer.py
    embedding_path = os.path.join(EMBEDDINGS_DIR, f"{roll_no}.pkl")
    with open(embedding_path, "wb") as f:
        pickle.dump({
            "roll_no":  roll_no,
            "name":     name,
            "encoding": avg_encoding
        }, f)

    print(f"\n  Embedding saved: {embedding_path}")
    print(f"  Successfully encoded: {success}/{len(image_paths)} images")
    return success


def main():
    print("\n" + "=" * 60)
    print("  ISESS — Student Face Capture & Enrollment")
    print("=" * 60)
    print(f"\n  Camera source: {IP_CAM_URL}")
    print("  To change: edit IP_CAM_URL in your .env file\n")

    # ── Collect student details ──────────────────────────────────
    print("-" * 60)
    print("  Enter student details:")
    print("-" * 60)

    roll_no       = input("\n  Roll Number    (e.g. CS2101)       : ").strip()
    name          = input("  Full Name      (e.g. Rahul Sharma)  : ").strip()
    major         = input("  Branch/Major   (e.g. CSE)           : ").strip()
    year          = input("  Year           (1/2/3/4)            : ").strip()
    starting_year = input("  Starting Year  (e.g. 2022)          : ").strip()
    email         = input("  Email          (Enter to skip)       : ").strip()
    phone         = input("  Phone          (Enter to skip)       : ").strip()

    # Validate required fields
    if not roll_no or not name:
        print("\n  ERROR: Roll number and name cannot be empty.")
        return

    # ── Create student image folder ──────────────────────────────
    # Format: Images/ROLLNO_Full Name/
    # This format is required by enroll_from_images.py
    student_folder = os.path.join(IMAGES_DIR, f"{roll_no}_{name}")
    os.makedirs(student_folder, exist_ok=True)

    print(f"\n  Student folder: {student_folder}")
    print(f"  Will capture {IMAGES_PER_POSE} images × {len(POSES)} poses "
          f"= {IMAGES_PER_POSE * len(POSES)} total\n")

    # ── Initialize Haar face detector ────────────────────────────
    # Used for real-time face detection during capture
    # (faster than face_recognition for live preview)
    classifier = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    if classifier.empty():
        print("  ERROR: Could not load face detector.")
        print("  Check your OpenCV installation.")
        return

    # ── Connect to IP camera ─────────────────────────────────────
    try:
        cap = open_camera()
    except RuntimeError as e:
        print(e)
        return

    # ── Show controls ────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  CONTROLS")
    print("=" * 60)
    print("  SPACE  →  Start current pose / manual capture")
    print("  A      →  Toggle auto-capture ON/OFF")
    print("  Q      →  Quit early (saves what was captured)")
    print("=" * 60 + "\n")

    all_saved_paths = []
    total_captured  = 0
    total_images    = IMAGES_PER_POSE * len(POSES)
    quit_early      = False

    # ── Main capture loop — one pose at a time ───────────────────
    for pose_idx, pose in enumerate(POSES):

        if quit_early:
            break

        pose_name = pose["name"]
        pose_num  = pose_idx + 1

        # Create subfolder for this pose
        # e.g. Images/CS2101_Rahul Sharma/front/
        pose_folder = os.path.join(student_folder, pose_name)
        os.makedirs(pose_folder, exist_ok=True)

        print(f"  ── Pose {pose_num}/{len(POSES)}: "
              f"{pose_name.upper()} ──────────────────")
        print(f"  {pose['instruction']}")
        print(f"  {pose['sub']}")
        print(f"  Press SPACE when ready...\n")

        pose_captured = 0
        auto_capture  = False
        waiting       = True    # waiting for SPACE before starting
        last_capture  = 0.0

        while pose_captured < IMAGES_PER_POSE:
            ret, frame = cap.read()

            if not ret or frame is None:
                # Lost connection to IP camera
                print("\n  WARNING: Lost camera connection, retrying...")
                time.sleep(0.5)
                continue

            # Flip frame horizontally — feels more natural (mirror effect)
            frame = cv2.flip(frame, 1)

            # Detect face in current frame
            face = detect_face(frame, classifier)

            # Draw face bounding box if detected
            if face is not None:
                fx, fy, fw, fh = face
                cv2.rectangle(frame,
                              (fx, fy),
                              (fx + fw, fy + fh),
                              pose["color"], 2)
                cv2.putText(frame,
                            "Face OK",
                            (fx, fy - 8),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, pose["color"], 1)
            else:
                # No face — warn user
                h_f, w_f = frame.shape[:2]
                cv2.putText(frame,
                            "No face detected — move closer",
                            (10, h_f // 2),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 0, 255), 2)

            # Draw UI overlay (instructions + progress bar)
            if waiting:
                draw_waiting_screen(frame, pose, pose_num, len(POSES))
            else:
                draw_overlay(frame, pose, pose_num, len(POSES),
                             total_captured, total_images)

            # Show auto-capture status
            if auto_capture and not waiting:
                cv2.putText(frame,
                            "AUTO",
                            (frame.shape[1] - 75, 95),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (0, 255, 0), 2)

            # Show current pose capture count
            if not waiting:
                cv2.putText(frame,
                            f"{pose_captured}/{IMAGES_PER_POSE}",
                            (frame.shape[1] - 100, 130),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, pose["color"], 2)

            cv2.imshow("ISESS — Face Capture", frame)
            key = cv2.waitKey(1) & 0xFF

            # ── Key handlers ─────────────────────────────────────

            if key == 32:  # SPACE
                if waiting:
                    # Start this pose
                    waiting      = False
                    auto_capture = True   # auto-capture on by default
                    last_capture = 0.0
                    print(f"  Capturing {pose_name}...")

                elif face is not None:
                    # Manual capture (when auto is off)
                    fname = (f"{roll_no}_{pose_name}"
                             f"_{pose_captured:03d}.jpg")
                    fpath = os.path.join(pose_folder, fname)
                    cv2.imwrite(fpath, frame)
                    all_saved_paths.append(fpath)
                    pose_captured  += 1
                    total_captured += 1
                    print(f"  [{pose_name}] Manual: "
                          f"{pose_captured}/{IMAGES_PER_POSE}")
                else:
                    print("  No face in frame — move closer to camera")

            elif key == ord("a"):  # A — toggle auto capture
                if not waiting:
                    auto_capture = not auto_capture
                    state = "ON" if auto_capture else "OFF"
                    print(f"  Auto-capture {state}")

            elif key == ord("q"):  # Q — quit early
                print(f"\n  Stopped early by user.")
                quit_early = True
                break

            # ── Auto capture logic ────────────────────────────────
            if (not waiting
                    and auto_capture
                    and face is not None
                    and (time.time() - last_capture) >= CAPTURE_DELAY):

                fname = (f"{roll_no}_{pose_name}"
                         f"_{pose_captured:03d}.jpg")
                fpath = os.path.join(pose_folder, fname)
                cv2.imwrite(fpath, frame)
                all_saved_paths.append(fpath)
                pose_captured  += 1
                total_captured += 1
                last_capture    = time.time()

                # Inline progress
                print(f"  [{pose_name}] {pose_captured}/{IMAGES_PER_POSE}",
                      end="\r")

        print(f"\n  Pose {pose_name.upper()} done — "
              f"{pose_captured} images saved.\n")

    # ── Release camera ───────────────────────────────────────────
    cap.release()
    cv2.destroyAllWindows()

    # ── Check if anything was captured ───────────────────────────
    if len(all_saved_paths) == 0:
        print("\n  No images captured. Enrollment cancelled.")
        return

    print(f"\n  Total images captured: {len(all_saved_paths)}")

    # ── Generate face encodings ──────────────────────────────────
    print("\n" + "=" * 60)
    print("  Generating face encodings...")
    print("=" * 60)

    success = save_embedding(roll_no, name, all_saved_paths)

    if success == 0:
        print("\n  Enrollment failed — could not generate encodings.")
        print("  Try again with better lighting and clearer face images.")
        return

    # ── Save student to SQLite database ─────────────────────────
    print("\n  Saving student record to database...")
    db.init_db()

    embedding_path = os.path.join(EMBEDDINGS_DIR, f"{roll_no}.pkl")

    db.add_student(
        roll_no        = roll_no,
        name           = name,
        embedding_path = embedding_path,
        major          = major         if major         else None,
        year           = int(year)     if year.isdigit()          else None,
        starting_year  = int(starting_year) if starting_year.isdigit() else None,
        email          = email         if email         else None,
        phone          = phone         if phone         else None,
    )

    print(f"  Saved: {roll_no} — {name}")

    # ── Final summary ────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  ENROLLMENT COMPLETE")
    print("=" * 60)
    print(f"  Roll Number   : {roll_no}")
    print(f"  Name          : {name}")
    print(f"  Major         : {major}")
    print(f"  Images saved  : {len(all_saved_paths)}")
    print(f"  Encoded from  : {success} images")
    print(f"  Image folder  : {student_folder}")
    print(f"  Embedding     : data/embeddings/{roll_no}.pkl")
    print("=" * 60)
    print("\n  To enroll another student run this script again.")
    print("  To start the exam run main_attendance.py\n")


if __name__ == "__main__":
    main()