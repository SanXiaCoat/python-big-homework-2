"""Evaluate frontal and profile models on their respective test splits."""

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
from data_utils import Pose, load_samples
from dataset_module import ThermalFaceDataset
from model import ThermalCNN
from training_core import pick_device


def evaluate_pose(pose: Pose, output_dir: Path) -> dict:
    checkpoint_path = output_dir / "best_model.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing {checkpoint_path}. Run train_by_pose.py first.")

    device = pick_device()
    samples = load_samples(pose=pose)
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

    with torch.no_grad():
        for images, labels_batch, _ in loader:
            images = images.to(device)
            logits = model(images)
            preds = logits.argmax(dim=1).cpu().numpy().tolist()
            y_pred.extend(preds)
            y_true.extend(labels_batch.numpy().tolist())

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
        "pose": pose,
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "test_size": len(y_true),
        "label_rule": checkpoint.get("label_rule"),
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
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix ({pose})")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    print(f"\n=== {pose} ===")
    print(json.dumps(metrics, indent=2))
    print(report)
    return metrics


def main() -> None:
    all_metrics = {}
    for pose in ("frontal", "profile"):
        all_metrics[pose] = evaluate_pose(pose, config.OUTPUT_DIR / pose)

    summary_path = config.OUTPUT_DIR / "pose_eval_summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(all_metrics, handle, indent=2)
    print(f"\nWrote {summary_path}")


if __name__ == "__main__":
    main()
