"""Train CNN with labels from environment-corrected temperature estimates."""

from __future__ import annotations

import config
from data_utils import load_samples
from training_core import train_samples


def main() -> None:
    if config.LABEL_MODE != "estimated_temp":
        raise RuntimeError(
            "Set config.LABEL_MODE = 'estimated_temp' or run calibrate_temperature.py first."
        )
    samples = load_samples(label_mode="estimated_temp")
    if not samples:
        raise RuntimeError("No samples found.")
    output_dir = config.OUTPUT_DIR / "estimated_temp"
    train_samples(
        samples,
        output_dir,
        run_name="estimated_temp",
        pose=None,
    )


if __name__ == "__main__":
    main()
