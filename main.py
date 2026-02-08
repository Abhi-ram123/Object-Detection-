import cv2
import time

net = cv2.dnn.readNet("dnn_model/yolov4.weights", "dnn_model/yolov4.cfg")
model = cv2.dnn_DetectionModel(net)
model.setInputParams(size=(320, 320), scale=1/255)

# Load class lists
classes = []
with open("dnn_model/classes.txt", "r") as file_object:
    for class_name in file_object.readlines():
        class_name = class_name.strip()
        classes.append(class_name)

print("Executing")

cap = cv2.VideoCapture(0)
# cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
# cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)


cv2.namedWindow("Frame")
c = 0
prev_x = 0

while True:

    ret, frame = cap.read()

    (class_ids, scores, bboxes) = model.detect(frame, confThreshold=0.3, nmsThreshold=.4)
    for class_id, score, bbox in zip(class_ids, scores, bboxes):
        (x, y, w, h) = bbox
        class_name = classes[class_id]

        if(prev_x and (x == prev_x or ((x < prev_x + 15) and (x > prev_x - 15))) and (y == prev_y or ((y < prev_y + 15) and (y > prev_y - 15)))):
            c += 1
            time.sleep(0.8)
        else:
            c = 0
        t = "Time" + "  :" +  str(c) + " secs"
        cv2.putText(frame, t, (x, y - 35), cv2.FONT_HERSHEY_PLAIN, 3, (200,0,50), 2)
        cv2.putText(frame, class_name, (x, y - 10), cv2.FONT_HERSHEY_PLAIN, 3, (200,0,50), 2)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (200,0,50), 3)

    for class_id, score, bbox in zip(class_ids, scores, bboxes):
        class_name = classes[class_id]

        if class_name == 'person':
            prev_x,prev_y,prev_w,prev_h = bbox
        else:
            prev_x = prev_y = 0

    cv2.imshow("Frame", frame)
    key = cv2.waitKey(1)
    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()
