"""Load Charlotte-ThermalFace images and build labeled samples."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image

import config
from temperature_utils import (
    Environment,
    TemperatureCalibration,
    face_p90_raw,
    load_calibration,
    parse_environment,
    temperature_to_label,
)


def sensation_to_label(sensation: int) -> int:
    """Map subjective thermal sensation to binary class."""
    return int(sensation >= config.ABNORMAL_SENSATION_THRESHOLD)

Pose = Literal["frontal", "profile"]
LabelMode = Literal["sensation", "estimated_temp"]


@dataclass(frozen=True)
class Sample:
    image_id: str
    subject: str
    image_path: Path
    sensation: int
    label: int  # 0 normal, 1 abnormal (depends on LABEL_MODE)
    landmark_count: int
    pose: Pose
    environment: Environment
    face_p90_raw: float
    estimated_temp_c: float


def count_landmarks(row: dict) -> int:
    """Count valid (x_i, y_i) pairs in a CSV row."""
    total = 0
    for index in range(73):
        x_val = str(row.get(f"x{index}", "")).strip()
        y_val = str(row.get(f"y{index}", "")).strip()
        if x_val and y_val:
            total += 1
    return total


def landmark_count_to_pose(count: int) -> Pose:
    """Frontal = dense landmarks; profile = sparse (dataset uses 72 vs 43)."""
    if count >= config.FRONTAL_MIN_LANDMARKS:
        return "frontal"
    return "profile"


def resolve_label(
    sensation: int,
    estimated_temp_c: float,
    calibration: TemperatureCalibration | None,
    label_mode: LabelMode | None = None,
) -> int:
    mode = label_mode or config.LABEL_MODE  # type: ignore[assignment]
    if mode == "sensation":
        return sensation_to_label(sensation)
    if calibration is None:
        calibration = load_calibration(config.TEMP_CALIBRATION_PATH)
    return temperature_to_label(estimated_temp_c, calibration.fever_threshold_c)


def _index_images(image_dir: Path) -> dict[str, Path]:
    exts = {".jpg", ".jpeg", ".tiff", ".tif", ".png"}
    index: dict[str, Path] = {}
    for path in image_dir.rglob("*"):
        if path.suffix.lower() in exts:
            index[path.stem.upper()] = path
    return index


def load_samples(
    annotation_dir: Path | None = None,
    image_dir: Path | None = None,
    pose: Pose | None = None,
    label_mode: LabelMode | None = None,
    calibration: TemperatureCalibration | None = None,
    *,
    compute_temperature: bool = True,
) -> list[Sample]:
    annotation_dir = annotation_dir or config.ANNOTATION_DIR
    image_dir = image_dir or config.IMAGE_DIR
    image_index = _index_images(image_dir)
    mode = label_mode or config.LABEL_MODE  # type: ignore[assignment]

    if mode == "estimated_temp" and calibration is None:
        calibration = load_calibration(config.TEMP_CALIBRATION_PATH)

    samples: list[Sample] = []
    for csv_path in sorted(annotation_dir.glob("S*.csv")):
        subject = csv_path.stem
        with csv_path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                image_id = str(row.get("ID", "")).strip()
                if not image_id:
                    continue
                raw_sensation = row.get("Sensation", "")
                if raw_sensation in ("", None):
                    continue
                try:
                    sensation = int(float(raw_sensation))
                except ValueError:
                    continue

                image_path = image_index.get(image_id.upper())
                if image_path is None:
                    continue

                landmark_count = count_landmarks(row)
                sample_pose = landmark_count_to_pose(landmark_count)
                if pose is not None and sample_pose != pose:
                    continue

                environment = parse_environment(row)
                if compute_temperature:
                    p90 = face_p90_raw(image_path, row)
                    if calibration is not None:
                        temp_c = calibration.estimate(p90, environment)
                    else:
                        temp_c = float("nan")
                else:
                    p90 = float("nan")
                    temp_c = float("nan")

                label = resolve_label(sensation, temp_c, calibration, mode)

                samples.append(
                    Sample(
                        image_id=image_id,
                        subject=subject,
                        image_path=image_path,
                        sensation=sensation,
                        label=label,
                        landmark_count=landmark_count,
                        pose=sample_pose,
                        environment=environment,
                        face_p90_raw=p90,
                        estimated_temp_c=temp_c,
                    )
                )
    return samples


def filter_by_pose(samples: list[Sample], pose: Pose) -> list[Sample]:
    return [sample for sample in samples if sample.pose == pose]


def load_thermal_image(path: Path) -> Image.Image:
    """Load thermal frame and convert to 8-bit grayscale for CNN input."""
    image = Image.open(path)
    if image.mode in ("I;16", "I", "F"):
        arr = np.asarray(image, dtype=np.float32)
        low, high = np.percentile(arr, (1, 99))
        if high <= low:
            low, high = arr.min(), arr.max()
        if high <= low:
            arr = np.zeros_like(arr, dtype=np.uint8)
        else:
            arr = np.clip((arr - low) / (high - low) * 255.0, 0, 255).astype(np.uint8)
        image = Image.fromarray(arr, mode="L")
    elif image.mode != "L":
        image = image.convert("L")
    return image


def summarize_samples(samples: list[Sample]) -> dict:
    labels = [s.label for s in samples]
    sensations = [s.sensation for s in samples]
    temps = [s.estimated_temp_c for s in samples if not np.isnan(s.estimated_temp_c)]
    pose_counts = {"frontal": 0, "profile": 0}
    for sample in samples:
        pose_counts[sample.pose] += 1
    summary = {
        "count": len(samples),
        "label_mode": config.LABEL_MODE,
        "normal": labels.count(0),
        "abnormal": labels.count(1),
        "sensation": {
            str(k): sensations.count(k) for k in sorted(set(sensations))
        },
        "pose": pose_counts,
        "landmark_count_min": min((s.landmark_count for s in samples), default=0),
        "landmark_count_max": max((s.landmark_count for s in samples), default=0),
    }
    if temps:
        summary["estimated_temp_c"] = {
            "min": float(min(temps)),
            "max": float(max(temps)),
            "mean": float(sum(temps) / len(temps)),
        }
    return summary
