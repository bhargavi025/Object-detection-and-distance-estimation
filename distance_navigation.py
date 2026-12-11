import cv2
import time
from ultralytics import YOLO

model = YOLO(
    r"D:\ERIC_PROJECT\runs\stage2_finetune\weights\best.pt"
)

FOCAL_LENGTH = 700

#3 considered value of object widths
OBJECT_WIDTHS = {
    "traffic_cone": 0.30,
    "guard_rail": 0.20,
    "road_barrier": 0.50,
    "stop_sign": 0.60
}

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print("Webcam not detected")
    raise SystemExit

ALPHA = 0.3

previous_time = time.time()

while True:

    ret, frame = cap.read()

    if not ret:
        break

    results = model.predict(
        frame,
        imgsz=416,
        conf=0.40,
        verbose=False
    )

    for result in results:

        for box in result.boxes:

            class_id = int(box.cls[0])
            class_name = model.names[class_id]

            if class_name not in OBJECT_WIDTHS:
                continue

            x1, y1, x2, y2 = map(
                int, box.xyxy[0].tolist()
            )

            # Bounding box pixel width
            pixel_width = x2 - x1

            if pixel_width <= 0:
                continue

            actual_width = OBJECT_WIDTHS[class_name]

            # Pinhole camera distance estimation
            distance = (
                FOCAL_LENGTH * actual_width
            ) / pixel_width

            # Navigation status
            if distance < 1.5:
                status = "STOP"
                color = (0, 0, 255)

            elif distance < 3.0:
                status = "CAUTION"
                color = (0, 165, 255)

            else:
                status = "SAFE"
                color = (0, 255, 0)

            # Draw bounding box
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            # Display distance
            label = f"{class_name}: {distance:.2f} m"

            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2
            )

            cv2.putText(
                frame,
                status,
                (x1, min(y2 + 20, 460)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2
            )

    current_time = time.time()
    fps = 1 / max(current_time - previous_time, 1e-6)
    previous_time = current_time

    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 0),
        2
    )

    cv2.imshow(
        "YOLO11n - Object Detection and Distance Estimation",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

