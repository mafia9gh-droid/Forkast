
from pathlib import Path
import time
import csv
import cv2
import torch
from ultralytics import YOLO

# Project paths
ROOT = Path(__file__).resolve().parents[1]

INPUT_VIDEO = ROOT / "data/videos/restaurant.mp4"
OUTPUT_VIDEO = ROOT / "outputs/detected_restaurant.mp4"
OUTPUT_CSV = ROOT / "outputs/detection_results.csv"

OUTPUT_VIDEO.parent.mkdir(parents=True, exist_ok=True)

# Model configuration
model = YOLO("yolo11n.pt")

TARGET_CLASSES = {
    "person",
    "dining table",
    "chair",
    "cup",
    "bowl"
}

class_ids = [
    idx for idx, name in model.names.items()
    if name in TARGET_CLASSES
]

device = 0 if torch.cuda.is_available() else "cpu"

print(f"Running on: {device}")
print(f"Target classes: {class_ids}")

if not INPUT_VIDEO.exists():
    raise FileNotFoundError(INPUT_VIDEO)

cap = cv2.VideoCapture(str(INPUT_VIDEO))

if not cap.isOpened():
    raise RuntimeError("Cannot open input video")

fps = cap.get(cv2.CAP_PROP_FPS) or 25
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

writer = cv2.VideoWriter(
    str(OUTPUT_VIDEO),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

if not writer.isOpened():
    cap.release()
    raise RuntimeError("Cannot create output video")

frame_count = 0
unique_people = set()
peak_occupancy = 0
start_time = time.time()

try:
    with open(OUTPUT_CSV, "w", newline="") as file:

        csv_writer = csv.writer(file)

        csv_writer.writerow([
            "frame",
            "timestamp",
            "track_id",
            "class",
            "confidence",
            "x1",
            "y1",
            "x2",
            "y2"
        ])

        while True:

            success, frame = cap.read()

            if not success:
                break

            frame_count += 1
            timestamp = (frame_count - 1) / fps

            results = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                classes=class_ids,
                conf=0.35,
                device=device,
                verbose=False
            )

            result = results[0]
            annotated = result.plot()

            people_count = 0

            for box in result.boxes:

                class_id = int(box.cls.item())
                class_name = model.names[class_id]
                confidence = float(box.conf.item())

                track_id = (
                    int(box.id.item())
                    if box.id is not None
                    else -1
                )

                x1, y1, x2, y2 = (
                    box.xyxy[0].cpu().tolist()
                )

                if class_name == "person":

                    people_count += 1

                    if track_id != -1:
                        unique_people.add(track_id)

                csv_writer.writerow([
                    frame_count,
                    round(timestamp, 2),
                    track_id,
                    class_name,
                    round(confidence, 3),
                    round(x1, 2),
                    round(y1, 2),
                    round(x2, 2),
                    round(y2, 2)
                ])

            peak_occupancy = max(
                peak_occupancy, people_count
            )

            cv2.putText(
                annotated,
                f"People: {people_count}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            cv2.putText(
                annotated,
                f"Unique IDs: {len(unique_people)}",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 255),
                2
            )

            writer.write(annotated)

            if frame_count % 100 == 0:
                print(
                    f"Processed {frame_count} frames"
                )

finally:
    cap.release()
    writer.release()

elapsed = time.time() - start_time

print("\n--- Forkast Detection Summary ---")
print(f"Processed frames: {frame_count}")
print(f"Unique person IDs: {len(unique_people)}")
print(f"Peak visible people: {peak_occupancy}")
print(f"Processing time: {elapsed:.2f} seconds")
print(f"Processing FPS: {frame_count / max(elapsed, 0.001):.2f}")
print(f"Saved video: {OUTPUT_VIDEO}")
print(f"Saved CSV: {OUTPUT_CSV}")
