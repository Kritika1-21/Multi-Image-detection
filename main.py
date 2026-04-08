import cv2
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

# Load YOLO model (slightly better than nano)
model = YOLO("yolov8s.pt")

# Initialize tracker
tracker = DeepSort(max_age=30)

# Load video (MAKE SURE NAME IS CORRECT)
cap = cv2.VideoCapture("imput_video.mp4")

# Check video
if not cap.isOpened():
    print("Error: Video not found")
    exit()

# Get properties safely
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30

print("Width:", width)
print("Height:", height)
print("FPS:", fps)

# MP4 writer (important fix)
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter("output.mp4", fourcc, fps, (width, height))

frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1

    # Optional: limit frames for faster run
    if frame_count > 300:
        break

    # YOLO detection with filtering
    results = model(frame, conf=0.5, iou=0.5)[0]

    detections = []

    for r in results.boxes.data.tolist():
        x1, y1, x2, y2, score, class_id = r

        # Only keep persons with good confidence
        if int(class_id) == 0 and score > 0.5:
            detections.append(([x1, y1, x2 - x1, y2 - y1], score, 'person'))

    # Tracking
    tracks = tracker.update_tracks(detections, frame=frame)

    for track in tracks:
        if not track.is_confirmed():
            continue

        track_id = track.track_id
        l, t, w, h = track.to_ltrb()

        # Draw bounding box
        cv2.rectangle(frame, (int(l), int(t)), (int(l + w), int(t + h)), (0, 255, 0), 2)

        # Draw ID label
        cv2.putText(frame, f"ID {track_id}", (int(l), int(t - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Write frame
    out.write(frame)

    # Show output
    cv2.imshow("Tracking", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
out.release()
cv2.destroyAllWindows()