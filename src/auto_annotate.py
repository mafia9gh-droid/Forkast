
from pathlib import Path
from ultralytics import YOLO
from collections import Counter
import torch
import json
import time

# Project paths
ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = ROOT / "data/extracted_frames"
LABEL_DIR = ROOT / "data/auto_labels_yolo11s_v2"

LABEL_DIR.mkdir(parents=True, exist_ok=True)

# Load YOLO11m model
MODEL_NAME = "yolo11s.pt"
model = YOLO(MODEL_NAME)

# Restaurant target classes
CLASSES = [
    "person",
    "dining table",
    "chair",
    "cup",
    "bowl"
]

class_mapping = {
    idx: CLASSES.index(name)
    for idx, name in model.names.items()
    if name in CLASSES
}

# GPU configuration
device = 0 if torch.cuda.is_available() else "cpu"

images = sorted(INPUT_DIR.rglob("*.jpg"))

if not images:
    raise RuntimeError("No images found")

counts = Counter()
empty_images = 0
total_boxes = 0

start_time = time.time()

print(f"Model: {MODEL_NAME}")
print(f"Device: {device}")
print(f"Total images: {len(images)}")

# Automatic annotation
for i, image in enumerate(images, start=1):

    results = model.predict(
        str(image),
        classes=list(class_mapping.keys()),
        conf=0.25,
        imgsz=960,
        device=device,
        verbose=False
    )

    relative_path = image.relative_to(INPUT_DIR)

    label_path = (
        LABEL_DIR / relative_path
    ).with_suffix(".txt")

    label_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    lines = []

    for box in results[0].boxes:

        original_id = int(box.cls.item())
        class_id = class_mapping[original_id]

        x, y, w, h = (
            box.xywhn[0].cpu().tolist()
        )

        lines.append(
            f"{class_id} {x:.6f} {y:.6f} "
            f"{w:.6f} {h:.6f}"
        )

        counts[CLASSES[class_id]] += 1
        total_boxes += 1

    label_path.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    if not lines:
        empty_images += 1

    if i % 25 == 0:
        print(f"Annotated {i}/{len(images)}")

elapsed = time.time() - start_time

# Generate annotation summary
summary = {
    "model": MODEL_NAME,
    "total_images": len(images),
    "images_with_detections": len(images) - empty_images,
    "images_without_detections": empty_images,
    "total_bounding_boxes": total_boxes,
    "processing_time_seconds": round(elapsed, 2),
    "class_counts": {
        name: counts[name]
        for name in CLASSES
    }
}

# Save class names
(LABEL_DIR / "classes.txt").write_text(
    "\n".join(CLASSES),
    encoding="utf-8"
)

# Save JSON report
(LABEL_DIR / "annotation_summary.json").write_text(
    json.dumps(summary, indent=4),
    encoding="utf-8"
)

print("\n--- YOLO11m Annotation Summary ---")
print(json.dumps(summary, indent=4))
print(f"\nLabels saved to: {LABEL_DIR}")

