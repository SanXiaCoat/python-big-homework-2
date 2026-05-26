"""Shared training loop for thermal CNN models."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

import config
from data_utils import Sample, summarize_samples
from dataset_module import ThermalFaceDataset
from model import ThermalCNN


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    if train:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for images, labels, _ in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += images.size(0)

    return total_loss / max(total, 1), correct / max(total, 1)


def plot_history(history: dict, output_dir: Path, title: str = "") -> None:
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, history["train_loss"], label="train")
    axes[0].plot(epochs, history["val_loss"], label="val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(epochs, history["train_acc"], label="train")
    axes[1].plot(epochs, history["val_acc"], label="val")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_dir / "training_curves.png", dpi=150)
    plt.close(fig)


def train_samples(
    samples: list[Sample],
    output_dir: Path,
    *,
    run_name: str,
    pose: str | None = None,
) -> float:
    """Train on samples and write artifacts under output_dir. Returns best val acc."""
    output_dir.mkdir(parents=True, exist_ok=True)
    device = pick_device()
    print(f"[{run_name}] device={device} samples={len(samples)}")

    if len(samples) < 20:
        raise RuntimeError(f"[{run_name}] too few samples ({len(samples)}) to train.")

    summary = summarize_samples(samples)
    print(f"[{run_name}] summary:", json.dumps(summary, indent=2))

    labels = [sample.label for sample in samples]
    if len(set(labels)) < 2:
        raise RuntimeError(f"[{run_name}] need both classes; got labels={set(labels)}")

    train_samples_split, val_samples_split = train_test_split(
        samples,
        test_size=1.0 - config.TRAIN_RATIO,
        random_state=config.RANDOM_SEED,
        stratify=labels,
    )

    train_loader = DataLoader(
        ThermalFaceDataset(train_samples_split, train=True),
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
    )
    val_loader = DataLoader(
        ThermalFaceDataset(val_samples_split, train=False),
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
    )

    model = ThermalCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    best_val_acc = 0.0
    checkpoint_path = output_dir / "best_model.pt"
    if config.LABEL_MODE == "estimated_temp":
        label_rule = (
            "T_est = f(face_p90, env-temp, distance, RH, airflow); "
            "abnormal if T_est >= fever_threshold_c (see temp_calibration.json)"
        )
    else:
        label_rule = (
            f"Sensation >= {config.ABNORMAL_SENSATION_THRESHOLD} -> abnormal"
        )

    for epoch in range(1, config.NUM_EPOCHS + 1):
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, optimizer, device, train=True
        )
        val_loss, val_acc = run_epoch(
            model, val_loader, criterion, optimizer, device, train=False
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(
            f"[{run_name}] Epoch {epoch:02d}/{config.NUM_EPOCHS} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_acc": val_acc,
                    "run_name": run_name,
                    "pose": pose,
                    "sample_count": len(samples),
                    "label_rule": label_rule,
                },
                checkpoint_path,
            )

    meta = {
        "run_name": run_name,
        "pose": pose,
        "best_val_acc": best_val_acc,
        "summary": summary,
        "frontal_min_landmarks": config.FRONTAL_MIN_LANDMARKS,
    }
    with (output_dir / "history.json").open("w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)
    with (output_dir / "run_meta.json").open("w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)

    plot_history(history, output_dir, title=run_name)
    print(f"[{run_name}] best val acc={best_val_acc:.4f} -> {checkpoint_path}")
    return best_val_acc
