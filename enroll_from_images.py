"""
Student enrollment script for ISESS - processes face images to generate embeddings.
Walks the Images/ directory, detects faces, computes encodings, and saves to embeddings directory.
"""
import os
import sys
import logging
import pickle
from glob import glob

import cv2
import numpy as np

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import IMAGES_DIR, EMBEDDINGS_DIR
import db

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s"
)
logger = logging.getLogger(__name__)


def print_banner():
    """Print startup banner."""
    print("\n" + "=" * 60)
    print("  ISESS - Student Enrollment")
    print("=" * 60 + "\n")


def process_student_folder(folder_path: str) -> tuple:
    """
    Process a student folder containing face images.
    
    Args:
        folder_path: Path to student folder (named roll_no_name)
        
    Returns:
        Tuple of (roll_no, name, encoding) or (None, None, None) on failure
    """
    folder_name = os.path.basename(folder_path)
    
    # Parse roll_no and name from folder name (split on first underscore)
    parts = folder_name.split('_', 1)
    if len(parts) < 2:
        logger.warning("Invalid folder name format: %s (expected roll_no_name)", folder_name)
        return None, None, None
    
    roll_no = parts[0].strip()
    name = parts[1].strip()
    
    if not roll_no or not name:
        logger.warning("Empty roll_no or name in folder: %s", folder_name)
        return None, None, None
    
    # Find all image files
    image_extensions = ('*.jpg', '*.jpeg', '*.png', '*.bmp')
    image_files = []
    for ext in image_extensions:
        image_files.extend(glob(os.path.join(folder_path, ext)))
        image_files.extend(glob(os.path.join(folder_path, ext.upper())))
    
    if not image_files:
        logger.warning("No images found in folder: %s", folder_name)
        return None, None, None
    
    logger.info("Processing %s (%s) - %d images", name, roll_no, len(image_files))
    
    # Collect encodings from all images
    encodings = []
    
    for img_path in image_files:
        try:
            # Load image
            img = cv2.imread(img_path)
            if img is None:
                logger.warning("Could not load image: %s", img_path)
                continue
            
            # Convert BGR to RGB
            rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Detect face locations
            import face_recognition
            face_locations = face_recognition.face_locations(rgb_img, model="hog")
            
            if not face_locations:
                logger.warning("No face detected in: %s", img_path)
                continue
            
            if len(face_locations) > 1:
                logger.warning("Multiple faces in: %s, using first", img_path)
            
            # Compute encoding for first face
            face_encodings = face_recognition.face_encodings(rgb_img, [face_locations[0]])
            
            if face_encodings:
                encodings.append(face_encodings[0])
                
        except Exception as e:
            logger.warning("Error processing %s: %s", img_path, e)
    
    if not encodings:
        logger.error("No valid encodings for student: %s", folder_name)
        return None, None, None
    
    # Average all encodings
    avg_encoding = np.mean(encodings, axis=0)
    
    logger.info("Generated encoding for %s from %d/%d images", 
                name, len(encodings), len(image_files))
    
    return roll_no, name, avg_encoding


def save_embedding(roll_no: str, name: str, encoding: np.ndarray) -> str:
    """
    Save student embedding to pickle file.
    
    Args:
        roll_no: Student roll number
        name: Student name
        encoding: Face encoding numpy array
        
    Returns:
        Path to saved embedding file
    """
    os.makedirs(EMBEDDINGS_DIR, exist_ok=True)
    
    embedding_path = os.path.join(EMBEDDINGS_DIR, f"{roll_no}.pkl")
    
    data = {
        "roll_no": roll_no,
        "name": name,
        "encoding": encoding
    }
    
    with open(embedding_path, 'wb') as f:
        pickle.dump(data, f)
    
    return embedding_path


def main():
    """Main enrollment function."""
    print_banner()
    
    # Check if Images directory exists
    if not os.path.exists(IMAGES_DIR):
        logger.error("Images directory not found: %s", IMAGES_DIR)
        print("\nPlease create the Images directory with student subfolders.")
        print("Expected structure: Images/{roll_no}_{name}/image1.jpg, image2.jpg, ...")
        print("Example: Images/CS2101_Rahul Sharma/front.jpg")
        sys.exit(1)
    
    # Find all student folders
    student_folders = [
        f for f in os.listdir(IMAGES_DIR)
        if os.path.isdir(os.path.join(IMAGES_DIR, f))
    ]
    
    if not student_folders:
        logger.warning("No student folders found in Images directory")
        print("\nNo student folders found.")
        print("Expected structure: Images/{roll_no}_{name}/")
        sys.exit(0)
    
    logger.info("Found %d student folders", len(student_folders))
    
    # Initialize database
    db.init_db()
    
    # Process each folder
    enrolled = 0
    failed = 0
    total_images = 0
    
    for folder_name in student_folders:
        folder_path = os.path.join(IMAGES_DIR, folder_name)
        
        roll_no, name, encoding = process_student_folder(folder_path)
        
        if roll_no and name and encoding is not None:
            # Save embedding
            embedding_path = save_embedding(roll_no, name, encoding)
            
            # Add to database
            db.add_student(roll_no, name, embedding_path)
            
            enrolled += 1
        else:
            failed += 1
    
    # Print summary
    print("\n" + "=" * 60)
    print("  ENROLLMENT SUMMARY")
    print("=" * 60)
    print(f"\n  Students enrolled: {enrolled}")
    print(f"  Failed: {failed}")
    print(f"\n  Embeddings saved to: {EMBEDDINGS_DIR}")
    print("\n" + "=" * 60 + "\n")
    
    if enrolled > 0:
        logger.info("Enrollment complete. Run setup_check.py to verify.")


if __name__ == "__main__":
    main()