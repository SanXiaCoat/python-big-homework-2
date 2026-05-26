"""Quick exploratory analysis of labels and sample images."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

import config
from data_utils import load_samples, load_thermal_image, summarize_samples


def main() -> None:
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    samples = load_samples()
    summary = summarize_samples(samples)
    print(json.dumps(summary, indent=2))

    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    shown = {0: 0, 1: 0}
    for sample in samples:
        label = sample.label
        if shown[label] >= 4:
            continue
        row, col = label, shown[label]
        axes[row, col].imshow(load_thermal_image(sample.image_path), cmap="inferno")
        axes[row, col].set_title(
            f"{sample.image_id} (S={sample.sensation}, {'abnormal' if label else 'normal'})"
        )
        axes[row, col].axis("off")
        shown[label] += 1
        if all(v >= 4 for v in shown.values()):
            break

    axes[0, 0].set_ylabel("Normal")
    axes[1, 0].set_ylabel("Abnormal")
    fig.suptitle("Sample thermal faces")
    fig.tight_layout()
    fig.savefig(config.OUTPUT_DIR / "sample_images.png", dpi=150)
    plt.close(fig)
    print(f"Wrote {config.OUTPUT_DIR / 'sample_images.png'}")


if __name__ == "__main__":
    main()
