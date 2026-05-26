"""Train separate CNNs for frontal (dense landmarks) and profile (sparse)."""

from __future__ import annotations

import json

import config
from data_utils import load_samples
from training_core import train_samples


def main() -> None:
    all_samples = load_samples()
    if not all_samples:
        raise RuntimeError("No samples found.")

    frontal = [s for s in all_samples if s.pose == "frontal"]
    profile = [s for s in all_samples if s.pose == "profile"]

    print(
        f"Pose split (landmarks>={config.FRONTAL_MIN_LANDMARKS} -> frontal): "
        f"frontal={len(frontal)}, profile={len(profile)}"
    )

    results = {}
    for pose, subset in [("frontal", frontal), ("profile", profile)]:
        out_dir = config.OUTPUT_DIR / pose
        best = train_samples(
            subset,
            out_dir,
            run_name=pose,
            pose=pose,
        )
        results[pose] = {"samples": len(subset), "best_val_acc": best}

    summary_path = config.OUTPUT_DIR / "pose_training_summary.json"
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "frontal_min_landmarks": config.FRONTAL_MIN_LANDMARKS,
                "results": results,
            },
            handle,
            indent=2,
        )
    print(f"Wrote {summary_path}")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
