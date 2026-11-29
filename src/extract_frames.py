
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parents[1]

SOURCES = {
    "real": ROOT / "data/videos",
    "synthetic": ROOT / "data/synthetic"
}

OUTPUT_DIR = ROOT / "data/extracted_frames"

total_images = 0

for category, folder in SOURCES.items():

    videos = sorted(folder.glob("*.mp4"))

    for video in videos:

        output = OUTPUT_DIR / category / video.stem
        output.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(video))

        if not cap.isOpened():
            print(f"Cannot open: {video.name}")
            continue

        fps = cap.get(cv2.CAP_PROP_FPS) or 25

        # Extract one image per second
        interval = max(1, round(fps))

        frame_count = 0
        saved = 0

        while True:

            success, frame = cap.read()

            if not success:
                break

            if frame_count % interval == 0:

                filename = (
                    output /
                    f"{video.stem}_{frame_count:06d}.jpg"
                )

                if cv2.imwrite(str(filename), frame):
                    saved += 1

            frame_count += 1

        cap.release()

        total_images += saved

        print(f"\nVideo: {video.name}")
        print(f"Category: {category}")
        print(f"Total frames: {frame_count}")
        print(f"Extracted images: {saved}")

print("\n--- Extraction Completed ---")
print(f"Total extracted images: {total_images}")
print(f"Saved to: {OUTPUT_DIR}")
