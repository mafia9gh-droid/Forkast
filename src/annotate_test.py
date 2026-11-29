
from pathlib import Path
from ultralytics import YOLO
import torch

ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = ROOT / "data/test_dataset/images"
LABEL_DIR = ROOT / "data/test_dataset/labels"

LABEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "yolo11m.pt"

DEVICE = 0 if torch.cuda.is_available() else "cpu"

CLASS_MAP = {
    0: 0,   # person
    60: 1,  # dining table
    56: 2,  # chair
    41: 3,  # cup
    45: 4   # bowl
}

model = YOLO(MODEL_NAME)

images = sorted(IMAGE_DIR.glob("*.jpg"))

total_boxes = 0

for image in images:

    result = model.predict(
        source=str(image),
        conf=0.20,
        imgsz=960,
        classes=list(CLASS_MAP.keys()),
        device=DEVICE,
        verbose=False
    )[0]

    lines = []

    for box in result.boxes:

        original_class = int(box.cls.item())
        class_id = CLASS_MAP[original_class]

        x, y, w, h = box.xywhn[0].tolist()

        lines.append(
            f"{class_id} {x:.6f} {y:.6f} "
            f"{w:.6f} {h:.6f}"
        )

    label_path = LABEL_DIR / f"{image.stem}.txt"

    label_path.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    total_boxes += len(lines)

    print(f"{image.name}: {len(lines)} boxes")

print("\n--- Annotation Complete ---")
print(f"Images: {len(images)}")
print(f"Bounding boxes: {total_boxes}")
print(f"Model: {MODEL_NAME}")
print(f"Labels saved to: {LABEL_DIR}")
