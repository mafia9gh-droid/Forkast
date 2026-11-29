
from pathlib import Path
import json
import cv2
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

CSV_PATH = ROOT / "outputs/detection_results.csv"
VIDEO_PATH = ROOT / "data/videos/restaurant.mp4"
OUTPUT_DIR = ROOT / "outputs/analytics"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if not CSV_PATH.exists():
    raise FileNotFoundError(CSV_PATH)

df = pd.read_csv(CSV_PATH)

if df.empty:
    raise ValueError("No detections found in CSV")

# Get video information
cap = cv2.VideoCapture(str(VIDEO_PATH))

fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

cap.release()

if fps <= 0 or total_frames <= 0:
    raise ValueError("Cannot read video metadata")

# Filter people
people = df[df["class"] == "person"].copy()

# Occupancy per frame, including empty frames
occupancy = (
    people.groupby("frame")
    .size()
    .reindex(range(1, total_frames + 1), fill_value=0)
)

# Unique tracked person IDs
valid_ids = people[people["track_id"] >= 0]

unique_people = valid_ids["track_id"].nunique()

# Object detection statistics
object_counts = df["class"].value_counts()

confidence = df.groupby("class")["confidence"].mean()

# Generate summary
summary = {
    "project": "Forkast",
    "total_frames": total_frames,
    "video_duration_seconds": round(total_frames / fps, 2),
    "unique_person_track_ids": int(unique_people),
    "average_visible_people": round(float(occupancy.mean()), 2),
    "peak_visible_people": int(occupancy.max()),
    "total_detections": int(len(df)),
    "average_confidence": round(float(df["confidence"].mean()), 3),
    "object_detections": {
        str(k): int(v)
        for k, v in object_counts.items()
    },
    "confidence_by_class": {
        str(k): round(float(v), 3)
        for k, v in confidence.items()
    }
}

# Save JSON report
with open(OUTPUT_DIR / "summary.json", "w") as file:
    json.dump(summary, file, indent=4)

# Occupancy chart
plt.figure(figsize=(12, 5))

plt.plot(
    (occupancy.index - 1) / fps,
    occupancy.values
)

plt.title("Restaurant Occupancy Over Time")
plt.xlabel("Time (seconds)")
plt.ylabel("Visible People")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "occupancy.png")
plt.close()

# Object detection chart
plt.figure(figsize=(10, 5))

object_counts.plot(kind="bar")

plt.title("Object Detection Statistics")
plt.xlabel("Object Class")
plt.ylabel("Detection Count")
plt.xticks(rotation=30)
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "object_counts.png")
plt.close()

# Confidence chart
plt.figure(figsize=(10, 5))

confidence.plot(kind="bar")

plt.title("Average Detection Confidence")
plt.ylabel("Confidence Score")
plt.ylim(0, 1)
plt.xticks(rotation=30)
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "confidence.png")
plt.close()

# Print summary
print("\n--- Forkast Analytics Summary ---")

print(json.dumps(summary, indent=4))

print(f"\nReports saved to: {OUTPUT_DIR}")
