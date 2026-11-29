
from pathlib import Path
from collections import Counter
import cv2
import json

ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = ROOT / "data/extracted_frames/real"
LABEL_DIR = ROOT / "data/auto_labels_yolo11s_v2/real"
OUTPUT_DIR = ROOT / "outputs/dataset_review"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = [
    "person",
    "dining table",
    "chair",
    "cup",
    "bowl"
]

COLORS = [
    (0, 255, 0),
    (255, 0, 0),
    (0, 255, 255),
    (255, 0, 255),
    (0, 165, 255)
]

images = sorted(IMAGE_DIR.rglob("*.jpg"))

if not images:
    raise RuntimeError(f"No images found: {IMAGE_DIR}")

if not LABEL_DIR.exists():
    raise FileNotFoundError(LABEL_DIR)

counts = Counter()
reviewed = 0
missing_labels = 0
empty_labels = 0

print(f"Real images found: {len(images)}")

for image_path in images:

    relative = image_path.relative_to(IMAGE_DIR)

    label_path = (
        LABEL_DIR / relative
    ).with_suffix(".txt")

    image = cv2.imread(str(image_path))

    if image is None:
        continue

    height, width = image.shape[:2]

    if not label_path.exists():
        missing_labels += 1
        continue

    lines = label_path.read_text().splitlines()

    if not lines:
        empty_labels += 1

    for line in lines:

        class_id, x, y, w, h = map(
            float, line.split()
        )

        class_id = int(class_id)

        x1 = int((x - w / 2) * width)
        y1 = int((y - h / 2) * height)
        x2 = int((x + w / 2) * width)
        y2 = int((y + h / 2) * height)

        color = COLORS[class_id]

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        cv2.putText(
            image,
            CLASSES[class_id],
            (x1, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2
        )

        counts[CLASSES[class_id]] += 1

    output_path = OUTPUT_DIR / relative

    output_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    if cv2.imwrite(str(output_path), image):
        reviewed += 1

summary = {
    "real_images": len(images),
    "preview_images_generated": reviewed,
    "missing_label_files": missing_labels,
    "empty_label_files": empty_labels,
    "class_counts": {
        name: counts[name]
        for name in CLASSES
    }
}

(OUTPUT_DIR / "review_summary.json").write_text(
    json.dumps(summary, indent=4),
    encoding="utf-8"
)

print("\n--- Dataset Review Summary ---")
print(json.dumps(summary, indent=4))
print(f"\nSaved to: {OUTPUT_DIR}")
