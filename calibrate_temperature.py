"""Fit environment-aware temperature model and fever threshold on the dataset."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

import config
from data_utils import load_samples, sensation_to_label  # noqa: F401 - used in build_feature_matrix
from temperature_utils import (
    Environment,
    TemperatureCalibration,
    face_p90_raw,
    parse_environment,
    save_calibration,
)


def load_annotation_rows() -> dict[str, dict]:
    rows: dict[str, dict] = {}
    for csv_path in sorted(config.ANNOTATION_DIR.glob("S*.csv")):
        with csv_path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                image_id = str(row.get("ID", "")).strip().upper()
                if image_id:
                    rows[image_id] = row
    return rows


def build_feature_matrix(samples, rows_by_id: dict[str, dict]):
    features = []
    targets = []
    sensation_labels = []

    # Weak supervision: expected skin-level offset above room air by sensation.
    offset_by_sensation = {-1: 8.0, 0: 10.0, 1: 12.0, 2: 14.0}

    for sample in samples:
        row = rows_by_id.get(sample.image_id.upper())
        if row is None:
            continue
        env = parse_environment(row)
        p90 = face_p90_raw(sample.image_path, row)
        features.append([p90, env.env_temp_c, env.distance, env.rh, env.airflow, 1.0])
        targets.append(env.env_temp_c + offset_by_sensation[sample.sensation])
        sensation_labels.append(sensation_to_label(sample.sensation))

    return np.array(features), np.array(targets), np.array(sensation_labels)


def main() -> None:
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    samples = load_samples(label_mode="sensation", compute_temperature=False)
    rows_by_id = load_annotation_rows()
    features, targets, sensation_labels = build_feature_matrix(samples, rows_by_id)

    coefficients, _, _, _ = np.linalg.lstsq(features, targets, rcond=None)
    estimates = features @ coefficients

    normal_mean = estimates[sensation_labels == 0].mean()
    abnormal_mean = estimates[sensation_labels == 1].mean()
    fever_threshold = (normal_mean + abnormal_mean) / 2.0

    calibration = TemperatureCalibration(
        coef_p90=float(coefficients[0]),
        coef_env=float(coefficients[1]),
        coef_distance=float(coefficients[2]),
        coef_rh=float(coefficients[3]),
        coef_airflow=float(coefficients[4]),
        coef_bias=float(coefficients[5]),
        fever_threshold_c=float(fever_threshold),
    )
    path = save_calibration(calibration)

    agreement = (estimates >= fever_threshold) == sensation_labels
    estimate_by_sensation = {}
    for sensation in sorted({sample.sensation for sample in samples}):
        mask = np.array([sample.sensation == sensation for sample in samples])
        estimate_by_sensation[str(sensation)] = float(estimates[mask].mean())

    summary = {
        "calibration_file": str(path),
        "sample_count": int(len(samples)),
        "fever_threshold_c": fever_threshold,
        "estimate_mean_by_sensation": estimate_by_sensation,
        "agreement_with_sensation_ge_1": float(agreement.mean()),
        "formula": (
            "T_est = c0*p90 + c1*env_temp + c2*distance + c3*rh + c4*airflow + bias"
        ),
        "coefficients": calibration.to_dict(),
        "note": (
            "Targets use env-temp plus sensation-based offset for fitting only; "
            "training labels use T_est vs fever_threshold_c."
        ),
    }

    summary_path = config.OUTPUT_DIR / "temp_calibration_summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
