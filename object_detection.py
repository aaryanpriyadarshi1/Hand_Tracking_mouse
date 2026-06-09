import cv2
from ultralytics import YOLO
from cvzone import cornerRect, putTextRect

# Load YOLO model
model = YOLO("yolov8n.pt")
model.fuse()

# Open webcam
cap = cv2.VideoCapture(0)

# Lower resolution for speed
cap.set(3, 640)
cap.set(4, 480)

while True:

    success, img = cap.read()

    if not success:
        break

    # YOLO Detection
    results = model(img, stream=True)

    for r in results:

        boxes = r.boxes

        for box in boxes:

            # Coordinates
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            w = x2 - x1
            h = y2 - y1

            # Confidence
            conf = round(float(box.conf[0]), 2)

            # Class
            cls = int(box.cls[0])

            class_name = model.names[cls]

            # Fancy Box
            cornerRect(img, (x1, y1, w, h), l=20, rt=2)

            # Label
            putTextRect(
                img,
                f'{class_name} {conf}',
                (max(0, x1), max(35, y1)),
                scale=1,
                thickness=2
            )

    cv2.imshow("YOLO Object Detection", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()