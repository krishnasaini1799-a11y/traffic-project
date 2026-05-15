import cv2
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture("traffic.mp4 (2).mp4")   # change name if needed

if not cap.isOpened():
    print("Error: Could not open video")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
if fps == 0:
    fps = 30

frame_width = 1024
frame_height = 576

# Move lines lower for better tracking
line1_y = 270
line2_y = 390
distance_meters = 12

vehicle_classes = [2, 3, 5, 7]   # car, bike, bus, truck
class_names = {
    2: "Car",
    3: "Bike",
    5: "Bus",
    7: "Truck"
}

entry_frame = {}
speed_done = {}
counted_ids = set()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (frame_width, frame_height))

    results = model.track(frame, persist=True, tracker="bytetrack.yaml")

    # draw lines
    cv2.line(frame, (0, line1_y), (frame.shape[1], line1_y), (0, 255, 0), 2)
    cv2.putText(frame, "GREEN LINE", (20, line1_y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.line(frame, (0, line2_y), (frame.shape[1], line2_y), (0, 0, 255), 2)
    cv2.putText(frame, "RED LINE", (20, line2_y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    vehicle_count = 0

    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        ids = results[0].boxes.id.cpu().numpy().astype(int)
        classes = results[0].boxes.cls.cpu().numpy().astype(int)

        for box, track_id, cls in zip(boxes, ids, classes):
            if cls not in vehicle_classes:
                continue

            vehicle_count += 1

            x1, y1, x2, y2 = map(int, box)
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)

            # box + center
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.circle(frame, (cx, cy), 4, (0, 255, 255), -1)

            # first crossing
            if track_id not in entry_frame and abs(cy - line1_y) < 20:
                entry_frame[track_id] = int(cap.get(cv2.CAP_PROP_POS_FRAMES))

            # second crossing
            if track_id in entry_frame and track_id not in counted_ids and abs(cy - line2_y) < 20:
                exit_frame = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
                frames_taken = exit_frame - entry_frame[track_id]

                if frames_taken > 0:
                    time_sec = frames_taken / fps
                    speed_kmph = (distance_meters / time_sec) * 3.6
                    speed_done[track_id] = speed_kmph
                    counted_ids.add(track_id)

            # label: only type + speed, no ID
            if track_id in speed_done:
                label = f"{class_names[cls]} {speed_done[track_id]:.1f} km/h"
            else:
                label = f"{class_names[cls]}"

            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)

    cv2.putText(frame, f"Vehicle Count: {vehicle_count}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("Traffic Speed Detection", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()