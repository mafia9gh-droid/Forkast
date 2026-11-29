
from pathlib import Path
from collections import Counter
from ultralytics import YOLO
import cv2
import torch
import pandas as pd
import json

TARGET_CLASSES = [0, 41, 45, 56, 60]

DEVICE = 0 if torch.cuda.is_available() else "cpu"


def process_media(
    input_path,
    output_dir,
    model_name="yolo11s.pt",
    confidence=0.35,
    progress_callback=None
):

    input_path = Path(input_path)
    output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(model_name)

    records = []
    people_counts = []

    is_image = input_path.suffix.lower() in [
        ".jpg", ".jpeg", ".png", ".bmp", ".webp"
    ]

    def collect_results(result, frame_number, timestamp):

        people = 0

        for box in result.boxes:

            class_id = int(box.cls.item())
            class_name = model.names[class_id]

            if class_name == "person":
                people += 1

            track_id = (
                int(box.id.item())
                if box.id is not None
                else None
            )

            x1, y1, x2, y2 = box.xyxy[0].tolist()

            records.append({
                "frame": frame_number,
                "timestamp": round(timestamp, 3),
                "track_id": track_id,
                "class": class_name,
                "confidence": round(
                    float(box.conf.item()), 4
                ),
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2
            })

        people_counts.append(people)

    if is_image:

        result = model.predict(
            str(input_path),
            classes=TARGET_CLASSES,
            conf=confidence,
            device=DEVICE,
            verbose=False
        )[0]

        output_path = output_dir / "detected_image.jpg"

        if not cv2.imwrite(
            str(output_path), result.plot()
        ):
            raise RuntimeError("Cannot save image.")

        collect_results(result, 1, 0)

        frame_count = 1
        duration = 0

        if progress_callback:
            progress_callback(1.0)

    else:

        cap = cv2.VideoCapture(str(input_path))

        if not cap.isOpened():
            raise RuntimeError("Cannot open video.")

        fps = cap.get(cv2.CAP_PROP_FPS)

        if fps <= 0:
            fps = 25

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        width = int(
            cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        output_path = (
            output_dir / "detected_video.mp4"
        )

        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height)
        )

        if not writer.isOpened():
            cap.release()
            raise RuntimeError("Cannot create video.")

        frame_count = 0

        try:

            while True:

                success, frame = cap.read()

                if not success:
                    break

                frame_count += 1

                result = model.track(
                    frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    classes=TARGET_CLASSES,
                    conf=confidence,
                    device=DEVICE,
                    verbose=False
                )[0]

                writer.write(result.plot())

                collect_results(
                    result,
                    frame_count,
                    (frame_count - 1) / fps
                )

                if progress_callback:
                    progress_callback(
                        min(
                            frame_count /
                            max(total_frames, 1),
                            1.0
                        )
                    )

        finally:
            cap.release()
            writer.release()

        if frame_count == 0:
            raise RuntimeError("No readable frames.")

        duration = frame_count / fps

        if progress_callback:
            progress_callback(1.0)

    columns = [
        "frame", "timestamp", "track_id",
        "class", "confidence",
        "x1", "y1", "x2", "y2"
    ]

    df = pd.DataFrame(records, columns=columns)

    df.to_csv(
        output_dir / "detection_results.csv",
        index=False
    )

    counts = Counter(
        record["class"] for record in records
    )

    summary = {
        "model": model_name,
        "media_type": "image" if is_image else "video",
        "total_frames": frame_count,
        "duration_seconds": round(duration, 2),
        "total_detections": len(records),
        "average_visible_people": round(
            sum(people_counts) / max(frame_count, 1),
            2
        ),
        "peak_visible_people": max(
            people_counts, default=0
        ),
        "unique_person_track_ids": (
            int(df.loc[
                df["class"] == "person", "track_id"
            ].nunique())
            if not is_image else None
        ),
        "object_counts": dict(counts),
        "confidence_threshold": confidence
    }

    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8"
    )

    return output_path, df, summary
