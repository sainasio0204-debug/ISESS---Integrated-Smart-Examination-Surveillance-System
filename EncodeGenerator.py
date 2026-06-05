"""
Legacy encoding generator for ISESS - alternative script for face encoding generation.
Maintains compatibility with existing face recognition workflows using EncodeFile.p format.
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

from config import IMAGES_DIR, ENCODE_FILE

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s"
)
logger = logging.getLogger(__name__)


def print_banner():
    """Print startup banner."""
    print("\n" + "=" * 60)
    print("  ISESS - Encode Generator (Legacy)")
    print("=" * 60 + "\n")


def find_images(path: str) -> list:
    """
    Find all images in a directory recursively.
    
    Args:
        path: Root directory path
        
    Returns:
        List of image file paths
    """
    extensions = ('*.jpg', '*.jpeg', '*.png', '*.bmp')
    images = []
    
    for ext in extensions:
        images.extend(glob(os.path.join(path, '**', ext), recursive=True))
        images.extend(glob(os.path.join(path, '**', ext.upper()), recursive=True))
    
    return images


def generate_encodings():
    """
    Generate face encodings from all images in IMAGES_DIR.
    Saves to EncodeFile.p in legacy format.
    """
    print_banner()
    
    if not os.path.exists(IMAGES_DIR):
        logger.error("Images directory not found: %s", IMAGES_DIR)
        return False
    
    # Find all images
    images = find_images(IMAGES_DIR)
    
    if not images:
        logger.warning("No images found in: %s", IMAGES_DIR)
        return False
    
    logger.info("Found %d images", len(images))
    
    # Import face_recognition
    try:
        import face_recognition
    except ImportError:
        logger.error("face_recognition not installed. Install with: pip install face-recognition")
        return False
    
    # Process images
    known_encodings = []
    known_names = []
    
    for img_path in images:
        try:
            # Extract name from path (parent folder name)
            parent_folder = os.path.basename(os.path.dirname(img_path))
            name = parent_folder.split('_', 1)[-1] if '_' in parent_folder else parent_folder
            
            # Load image
            img = cv2.imread(img_path)
            if img is None:
                logger.warning("Could not load: %s", img_path)
                continue
            
            # Convert to RGB
            rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Detect faces
            face_locations = face_recognition.face_locations(rgb_img, model="hog")
            
            if not face_locations:
                logger.warning("No face in: %s", img_path)
                continue
            
            # Get encodings
            encodings = face_recognition.face_encodings(rgb_img, face_locations)
            
            for encoding in encodings:
                known_encodings.append(encoding)
                known_names.append(name)
                
        except Exception as e:
            logger.warning("Error processing %s: %s", img_path, e)
    
    if not known_encodings:
        logger.error("No encodings generated")
        return False
    
    # Save to file
    data = {"encodings": known_encodings, "names": known_names}
    
    with open(ENCODE_FILE, 'wb') as f:
        pickle.dump(data, f)
    
    logger.info("Saved %d encodings to %s", len(known_encodings), ENCODE_FILE)
    
    return True


def main():
    """Main function."""
    success = generate_encodings()
    
    if success:
        print("\n" + "=" * 60)
        print("  Encoding generation complete!")
        print(f"  Output: {ENCODE_FILE}")
        print("=" * 60 + "\n")
    else:
        print("\nEncoding generation failed. Check logs for details.\n")
        sys.exit(1)


if __name__ == "__main__":
    main()