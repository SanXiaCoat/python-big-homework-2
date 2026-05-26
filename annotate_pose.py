"""Export pose labels (frontal vs profile) from landmark counts."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import config
from data_utils import count_landmarks, landmark_count_to_pose, load_samples


def export_pose_manifest(output_path: Path | None = None) -> None:
    output_path = output_path or config.OUTPUT_DIR / "pose_manifest.csv"
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rows_out = []
    stats = {"frontal": 0, "profile": 0, "skipped_no_image": 0}

    for csv_path in sorted(config.ANNOTATION_DIR.glob("S*.csv")):
        subject = csv_path.stem
        with csv_path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                image_id = str(row.get("ID", "")).strip()
                if not image_id:
                    continue
                landmark_count = count_landmarks(row)
                pose = landmark_count_to_pose(landmark_count)
                rows_out.append(
                    {
                        "ID": image_id,
                        "subject": subject,
                        "landmark_count": landmark_count,
                        "pose": pose,
                    }
                )
                stats[pose] += 1

    matched_samples = load_samples()
    matched = {s.image_id.upper(): s for s in matched_samples}
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["ID", "subject", "landmark_count", "pose", "has_image"],
        )
        writer.writeheader()
        for row in rows_out:
            has_image = row["ID"].upper() in matched
            if not has_image:
                stats["skipped_no_image"] += 1
            writer.writerow({**row, "has_image": int(has_image)})

    summary_path = config.OUTPUT_DIR / "pose_summary.json"
    summary = {
        "rule": (
            f"frontal if landmark_count >= {config.FRONTAL_MIN_LANDMARKS}, "
            "else profile"
        ),
        "annotated_rows": len(rows_out),
        "matched_images": len(matched_samples),
        "matched_by_pose": {
            "frontal": sum(1 for s in matched_samples if s.pose == "frontal"),
            "profile": sum(1 for s in matched_samples if s.pose == "profile"),
        },
        "csv_stats_all_rows": stats,
    }
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"Wrote {output_path}")
    print(f"Wrote {summary_path}")


def main() -> None:
    export_pose_manifest()


if __name__ == "__main__":
    main()
