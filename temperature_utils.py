"""Estimate corrected facial temperature from radiometric data and environment."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

import config


@dataclass(frozen=True)
class Environment:
    distance: float
    rh: float
    airflow: float
    env_temp_c: float


@dataclass(frozen=True)
class TemperatureCalibration:
    coef_p90: float
    coef_env: float
    coef_distance: float
    coef_rh: float
    coef_airflow: float
    coef_bias: float
    fever_threshold_c: float

    def estimate(self, face_p90_raw: float, env: Environment) -> float:
        return (
            self.coef_p90 * face_p90_raw
            + self.coef_env * env.env_temp_c
            + self.coef_distance * env.distance
            + self.coef_rh * env.rh
            + self.coef_airflow * env.airflow
            + self.coef_bias
        )

    def to_dict(self) -> dict:
        return {
            "coef_p90": self.coef_p90,
            "coef_env": self.coef_env,
            "coef_distance": self.coef_distance,
            "coef_rh": self.coef_rh,
            "coef_airflow": self.coef_airflow,
            "coef_bias": self.coef_bias,
            "fever_threshold_c": self.fever_threshold_c,
        }

    @classmethod
    def from_dict(cls, data: dict) -> TemperatureCalibration:
        return cls(
            coef_p90=float(data["coef_p90"]),
            coef_env=float(data["coef_env"]),
            coef_distance=float(data["coef_distance"]),
            coef_rh=float(data["coef_rh"]),
            coef_airflow=float(data["coef_airflow"]),
            coef_bias=float(data["coef_bias"]),
            fever_threshold_c=float(data["fever_threshold_c"]),
        )


def parse_environment(row: dict) -> Environment:
    return Environment(
        distance=float(row["Distance"]),
        rh=float(row["RH"]),
        airflow=float(row["Airflow"]),
        env_temp_c=float(row["env-temp"]),
    )


def landmarks_bbox(row: dict, shape: tuple[int, int]) -> tuple[int, int, int, int] | None:
    """Return (x0, y0, x1, y1) from CSV landmarks, with padding."""
    height, width = shape
    xs, ys = [], []
    for index in range(73):
        x_val = str(row.get(f"x{index}", "")).strip()
        y_val = str(row.get(f"y{index}", "")).strip()
        if x_val and y_val:
            xs.append(int(float(x_val)))
            ys.append(int(float(y_val)))
    if not xs:
        return None
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    pad = int(0.1 * max(x1 - x0, y1 - y0))
    x0 = max(0, x0 - pad)
    y0 = max(0, y0 - pad)
    x1 = min(width, x1 + pad)
    y1 = min(height, y1 + pad)
    return x0, y0, x1, y1


def face_p90_raw(image_path: Path, row: dict) -> float:
    """90th-percentile radiometric value inside the landmark face box."""
    image = Image.open(image_path)
    array = np.asarray(image, dtype=np.float32)
    bbox = landmarks_bbox(row, array.shape)
    if bbox is None:
        region = array
    else:
        x0, y0, x1, y1 = bbox
        region = array[y0:y1, x0:x1]
    return float(np.percentile(region, 90))


def temperature_to_label(temp_c: float, threshold_c: float) -> int:
    """1 = estimated fever-level temperature, 0 = normal."""
    return int(temp_c >= threshold_c)


def default_calibration_path() -> Path:
    return config.OUTPUT_DIR / "temp_calibration.json"


def load_calibration(path: Path | None = None) -> TemperatureCalibration:
    path = path or default_calibration_path()
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run: python calibrate_temperature.py"
        )
    with path.open(encoding="utf-8") as handle:
        return TemperatureCalibration.from_dict(json.load(handle))


def save_calibration(calibration: TemperatureCalibration, path: Path | None = None) -> Path:
    path = path or default_calibration_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(calibration.to_dict(), handle, indent=2)
    return path
