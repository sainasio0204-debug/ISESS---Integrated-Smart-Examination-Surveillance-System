import cv2
import sys
import os
from dotenv import load_dotenv
load_dotenv()

sys.path.insert(0, '.')
from module_b.object_detector import ObjectDetector
from module_b.pose_estimator import PoseEstimator

IP_CAM = os.getenv('CAM_02_URL', 'http://192.168.29.100:8080/video')
detector = ObjectDetector()
pose     = PoseEstimator()
cap = cv2.VideoCapture(IP_CAM)
print('Connecting to:', IP_CAM)
print('Press Q to quit')

while True:
    ret, frame = cap.read()
    if not ret:
        continue
    frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    detections  = detector.detect(frame)
    pose_events = pose.estimate(frame, 'TEST_SEAT')
    for d in detections:
        print('OBJECT: {} ({:.2f})'.format(d['class_name'], d['confidence']))
    for p in pose_events:
        print('POSE:   {} - {}'.format(p['event_type'], p['direction']))
    for d in detections:
        x1,y1,x2,y2 = d['bbox']
        cv2.rectangle(frame,(x1,y1),(x2,y2),(0,0,255),2)
        cv2.putText(frame, d['class_name'], (x1,y1-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
    cv2.imshow('ISESS Detection Test', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()