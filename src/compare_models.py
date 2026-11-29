
from pathlib import Path
from collections import Counter
import time
import csv
import cv2
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

VIDEO = ROOT / "data/videos/restaurant.mp4"
OUTPUT = ROOT / "outputs/model_comparison.csv"

MODELS = [
    "yolo11n.pt",
    "yolo11s.pt",
    "yolo11m.pt",
    "yolov8s.pt"
]

TARGET_CLASSES = [
    "person",
    "chair",
    "dining table",
    "cup",
    "bowl"
]

device = 0 if torch.cuda.is_available() else "cpu"

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "model",
        "frames",
        "total_detections",
        "average_confidence",
        "processing_seconds",
        "processing_fps",
        *TARGET_CLASSES
    ])

    for model_name in MODELS:

        print(f"\nTesting {model_name}")

        model = YOLO(model_name)

        class_ids = [
            idx for idx, name in model.names.items()
            if name in TARGET_CLASSES
        ]

        cap = cv2.VideoCapture(str(VIDEO))

        if not cap.isOpened():
            raise RuntimeError("Cannot open video")

        counts = Counter()
        confidence_sum = 0
        total = 0
        frames = 0

        start = time.perf_counter()

        try:
            while True:

                success, frame = cap.read()

                if not success:
                    break

                result = model.predict(
                    frame,
                    classes=class_ids,
                    conf=0.35,
                    device=device,
                    verbose=False
                )[0]

                frames += 1

                for box in result.boxes:

                    name = model.names[int(box.cls.item())]

                    counts[name] += 1
                    confidence_sum += float(box.conf.item())
                    total += 1

                if frames % 100 == 0:
                    print(f"Processed {frames} frames")

        finally:
            cap.release()

        elapsed = time.perf_counter() - start

        avg_conf = confidence_sum / max(total, 1)
        speed = frames / max(elapsed, 0.001)

        writer.writerow([
            model_name,
            frames,
            total,
            round(avg_conf, 3),
            round(elapsed, 2),
            round(speed, 2),
            *[counts[name] for name in TARGET_CLASSES]
        ])

        file.flush()

        print(f"Detections: {total}")
        print(f"Confidence: {avg_conf:.3f}")
        print(f"FPS: {speed:.2f}")
        print(f"Classes: {dict(counts)}")

        del model

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

print(f"\nComparison saved to: {OUTPUT}")
