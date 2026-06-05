"""
Clip saver module for ISESS - manages ring buffer for video clips and saves incident footage.
Records pre-incident frames from buffer and post-incident frames to create complete evidence clips.
"""
import os
import sys
import logging
import threading
from datetime import datetime
from collections import deque
from typing import Optional
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    RECORDINGS_CAM02, RING_BUFFER_FRAMES, CLIP_POST_SECONDS,
    VIDEO_FPS, VIDEO_CODEC
)

logger = logging.getLogger(__name__)


class ClipSaver:
    """
    Clip saver that maintains a ring buffer of frames and saves video clips on incidents.
    Records pre-incident frames from buffer and post-incident frames from camera.
    """
    
    def __init__(self, camera_index: int = 2):
        """
        Initialize the clip saver with ring buffer.
        
        Args:
            camera_index: Camera index for potential fallback (not used directly)
        """
        self._buffer: deque = deque(maxlen=RING_BUFFER_FRAMES)
        self._saving = False
        self._camera_index = camera_index
        
        # Ensure recordings directory exists
        os.makedirs(RECORDINGS_CAM02, exist_ok=True)
        
        logger.info("ClipSaver initialized with buffer size %d frames", RING_BUFFER_FRAMES)
    
    def push(self, frame: np.ndarray) -> None:
        """
        Push a frame to the ring buffer.
        
        Args:
            frame: BGR image as numpy array
        """
        self._buffer.append(frame.copy())
    
    def save_clip(self, session_id: str, seat_no: str,
                  event_type: str, cap: cv2.VideoCapture) -> str:
        """
        Save a video clip including pre-incident and post-incident frames.
        Runs in a daemon thread to avoid blocking detection loop.
        
        Args:
            session_id: Exam session identifier
            seat_no: Seat number where incident occurred
            event_type: Type of incident
            cap: OpenCV VideoCapture object for post-incident frames
            
        Returns:
            Clip file path immediately (writing happens asynchronously)
        """
        # Build filename
        timestamp = datetime.now().strftime('%H%M%S')
        filename = f"{session_id}_{seat_no}_{event_type}_{timestamp}.mp4"
        clip_path = os.path.join(RECORDINGS_CAM02, filename)
        
        # Start saving in background thread
        thread = threading.Thread(
            target=self._save_clip_thread,
            args=(clip_path, cap),
            daemon=True
        )
        thread.start()
        
        logger.info("Clip save initiated: %s", clip_path)
        return clip_path
    
    def _save_clip_thread(self, clip_path: str, cap: cv2.VideoCapture) -> None:
        """
        Internal method to save clip in background thread.
        
        Args:
            clip_path: Full path for the output clip
            cap: VideoCapture object for post-incident frames
        """
        if len(self._buffer) == 0:
            logger.warning("No frames in buffer, skipping clip save")
            return
        
        try:
            # Get frame dimensions from buffer
            sample_frame = self._buffer[-1]
            h, w = sample_frame.shape[:2]
            
            # Initialize video writer
            fourcc = cv2.VideoWriter_fourcc(*VIDEO_CODEC)
            out = cv2.VideoWriter(clip_path, fourcc, VIDEO_FPS, (w, h))
            
            if not out.isOpened():
                logger.error("Failed to open VideoWriter for %s", clip_path)
                return
            
            # Write all buffered frames (pre-incident)
            for frame in self._buffer:
                out.write(frame)
            
            # Capture and write post-incident frames
            post_frames = int(CLIP_POST_SECONDS * VIDEO_FPS)
            frames_captured = 0
            
            while frames_captured < post_frames:
                ret, frame = cap.read()
                if ret:
                    out.write(frame)
                    frames_captured += 1
                else:
                    break
            
            out.release()
            logger.info("Clip saved: %s (%d pre + %d post frames)",
                        clip_path, len(self._buffer), frames_captured)
            
        except Exception as e:
            logger.error("Failed to save clip: %s", e)
    
    def clear_buffer(self) -> None:
        """Clear the ring buffer."""
        self._buffer.clear()
    
    def get_buffer_size(self) -> int:
        """Get current number of frames in buffer."""
        return len(self._buffer)