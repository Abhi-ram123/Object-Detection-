import cv2
from ultralytics import YOLO
import os
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"

model = YOLO('yolov8m.pt')

video_path = "C:\\Users\\Abhiram Reddy\\Downloads\\test.mp4"
cap = cv2.VideoCapture(video_path)

ret = True

while ret:
    ret, frame = cap.read()
    if ret:
        results = model.track(frame, persist=True)
        frame_ = results[0].plot()
        cv2.imshow('frame', frame_)
        if cv2.waitKey(25) & 0xFF == ord('q'):
            break