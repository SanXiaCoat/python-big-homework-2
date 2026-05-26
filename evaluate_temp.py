"""Evaluate model trained on estimated-temperature labels."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

import config
from data_utils import load_samples
from dataset_module import ThermalFaceDataset
from model import ThermalCNN
from temperature_utils import load_calibration
from training_core import pick_device


def main() -> None:
    output_dir = config.OUTPUT_DIR / "estimated_temp"
    checkpoint_path = output_dir / "best_model.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing {checkpoint_path}. Run train_temp.py first.")

    calibration = load_calibration(config.TEMP_CALIBRATION_PATH)
    device = pick_device()
    samples = load_samples(label_mode="estimated_temp")
    labels = [s.label for s in samples]
    _, test_samples = train_test_split(
        samples,
        test_size=1.0 - config.TRAIN_RATIO,
        random_state=config.RANDOM_SEED,
        stratify=labels,
    )

    loader = DataLoader(
        ThermalFaceDataset(test_samples, train=False),
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
    )

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = ThermalCNN().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    y_true: list[int] = []
    y_pred: list[int] = []
    temps: list[float] = []

    with torch.no_grad():
        for images, labels_batch, _ in loader:
            images = images.to(device)
            logits = model(images)
            preds = logits.argmax(dim=1).cpu().numpy().tolist()
            y_pred.extend(preds)
            y_true.extend(labels_batch.numpy().tolist())

    for sample in test_samples:
        temps.append(sample.estimated_temp_c)

    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", pos_label=1, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    report = classification_report(
        y_true,
        y_pred,
        target_names=["normal", "abnormal"],
        digits=4,
        zero_division=0,
    )

    metrics = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "test_size": len(y_true),
        "label_mode": "estimated_temp",
        "fever_threshold_c": calibration.fever_threshold_c,
        "label_rule": (
            f"T_est >= {calibration.fever_threshold_c:.2f} C -> abnormal; "
            "T_est from face p90 + env-temp + distance + RH + airflow"
        ),
        "test_temp_c_mean_normal": float(
            sum(t for s, t in zip(test_samples, temps) if s.label == 0)
            / max(1, sum(1 for s in test_samples if s.label == 0))
        ),
        "test_temp_c_mean_abnormal": float(
            sum(t for s, t in zip(test_samples, temps) if s.label == 1)
            / max(1, sum(1 for s in test_samples if s.label == 1))
        ),
    }

    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    with (output_dir / "classification_report.txt").open(
        "w", encoding="utf-8"
    ) as handle:
        handle.write(report)

    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["normal", "abnormal"],
        yticklabels=["normal", "abnormal"],
        ax=ax,
    )
    ax.set_title("Confusion Matrix (estimated temp labels)")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    print(json.dumps(metrics, indent=2))
    print(report)


if __name__ == "__main__":
    main()
