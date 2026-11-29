
from pathlib import Path
import cv2
import numpy as np
import json

ROOT = Path(__file__).resolve().parents[1]

VIDEO_DIR = ROOT / "data/test_videos"
IMAGE_DIR = ROOT / "data/test_dataset/images"
LABEL_DIR = ROOT / "data/test_dataset/labels"

IMAGE_DIR.mkdir(parents=True, exist_ok=True)
LABEL_DIR.mkdir(parents=True, exist_ok=True)

TARGET_IMAGES = 15

videos = sorted([
    p for p in VIDEO_DIR.iterdir()
    if p.suffix.lower() in [".mp4", ".avi", ".mov", ".mkv"]
])

if not videos:
    raise RuntimeError("No test videos found.")

total_saved = 0
video_results = []

for i, video in enumerate(videos):

    cap = cv2.VideoCapture(str(video))

    if not cap.isOpened():
        print(f"Cannot open: {video.name}")
        continue

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if frame_count <= 0:
        cap.release()
        continue

    target = TARGET_IMAGES // len(videos)

    if i < TARGET_IMAGES % len(videos):
        target += 1

    target = min(target, frame_count)

    frame_indices = np.linspace(
        0,
        frame_count - 1,
        target,
        dtype=int
    )

    saved = 0

    for frame_index in frame_indices:

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            int(frame_index)
        )

        success, frame = cap.read()

        if not success:
            continue

        filename = (
            f"test_{i+1:02d}_"
            f"{video.stem}_{frame_index:06d}.jpg"
        )

        output_path = IMAGE_DIR / filename

        if cv2.imwrite(str(output_path), frame):
            saved += 1
            total_saved += 1

    cap.release()

    video_results.append({
        "video": video.name,
        "total_frames": frame_count,
        "images_extracted": saved
    })

    print(f"{video.name}: {saved} images")

summary = {
    "total_videos": len(videos),
    "target_images": TARGET_IMAGES,
    "total_test_images": total_saved,
    "videos": video_results
}

summary_path = (
    ROOT / "data/test_dataset/test_summary.json"
)

summary_path.write_text(
    json.dumps(summary, indent=4),
    encoding="utf-8"
)

print("\n--- Test Dataset Summary ---")
print(json.dumps(summary, indent=4))
print(f"\nImages saved to: {IMAGE_DIR}")
