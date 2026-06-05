# test_camera.py
import cv2
import os
from dotenv import load_dotenv

load_dotenv()

IP_CAM_URL = os.getenv("IP_CAM_URL", "http://172.20.228.92:8080/video")

print(f"Connecting to: {IP_CAM_URL}")
cap = cv2.VideoCapture(IP_CAM_URL)

if not cap.isOpened():
    print("FAILED — could not open stream")
else:
    ret, frame = cap.read()
    if ret:
        print(f"SUCCESS — frame shape: {frame.shape}, dtype: {frame.dtype}")
        cv2.imshow("Camera Test — press Q to quit", frame)
        while True:
            ret, frame = cap.read()
            if ret:
                cv2.imshow("Camera Test — press Q to quit", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    else:
        print("FAILED — stream opened but could not read frame")

cap.release()
cv2.destroyAllWindows()