"""Train CNN on all facial thermal images (mixed poses)."""

from __future__ import annotations

import config
from data_utils import load_samples
from training_core import train_samples


def main() -> None:
    samples = load_samples()
    if not samples:
        raise RuntimeError(
            "No labeled images found. Place Charlotte-ThermalFace under dataset/."
        )
    train_samples(samples, config.OUTPUT_DIR, run_name="all", pose=None)


if __name__ == "__main__":
    main()
