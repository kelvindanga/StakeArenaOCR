"""Download the selected public eFootball datasets through Roboflow's official SDK.

Prerequisites:
    pip install -r requirements-datasets.txt
    Set ROBOFLOW_API_KEY in your local environment (never commit it).

Usage:
    python scripts/download_public_datasets.py
    python scripts/download_public_datasets.py --dataset scoreboard
    python scripts/download_public_datasets.py --output datasets/online

The exports contain object-detection annotations, not verified OCR transcripts.
This script preserves the original exports and creates a flat image folder plus
an empty ground-truth template for manual transcription.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

DATASETS = {
    "scoreboard": {
        "workspace": "efootballscoreboard",
        "project": "efootball-scoreboard",
        "version": 7,
        "license": "CC BY 4.0",
        "url": "https://universe.roboflow.com/efootballscoreboard/efootball-scoreboard",
    },
    "analytics-ui": {
        "workspace": "enxaiet",
        "project": "efootball-analytics-ui",
        "version": 1,
        "license": "Public Domain",
        "url": "https://universe.roboflow.com/enxaiet/efootball-analytics-ui",
    },
}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def safe_copy_images(source: Path, destination: Path, dataset_name: str) -> list[dict[str, str]]:
    destination.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, str]] = []
    candidates = sorted(
        p for p in source.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        and destination not in p.parents
    )
    for image in candidates:
        digest = hashlib.sha1(str(image.relative_to(source)).encode("utf-8")).hexdigest()[:8]
        target_name = f"{dataset_name}_{digest}_{image.name}"
        target = destination / target_name
        shutil.copy2(image, target)
        records.append({
            "filename": target_name,
            "source_file": str(image.relative_to(source)),
            "dataset": dataset_name,
        })
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["all", *DATASETS], default="all")
    parser.add_argument("--output", type=Path, default=Path("datasets/online"))
    args = parser.parse_args()

    api_key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
    if not api_key:
        parser.error(
            "ROBOFLOW_API_KEY is not set. Create a Roboflow API key and set it "
            "locally; do not paste it into source code or commit it."
        )

    try:
        from roboflow import Roboflow
    except ImportError:
        print("Missing dependency. Run: pip install -r requirements-datasets.txt", file=sys.stderr)
        return 2

    rf = Roboflow(api_key=api_key)
    selected = DATASETS if args.dataset == "all" else {args.dataset: DATASETS[args.dataset]}
    all_records: list[dict[str, str]] = []

    for name, metadata in selected.items():
        raw_dir = args.output / name / "roboflow_export"
        image_dir = args.output / name / "images"
        raw_dir.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {name} ({metadata['workspace']}/{metadata['project']}/{metadata['version']})...")
        project = rf.workspace(metadata["workspace"]).project(metadata["project"])
        project.version(metadata["version"]).download("coco", location=str(raw_dir))
        records = safe_copy_images(raw_dir, image_dir, name)
        for record in records:
            record.update({"license": metadata["license"], "source_url": metadata["url"]})
        all_records.extend(records)
        print(f"  copied {len(records)} images to {image_dir}")

        template = {record["filename"]: {"text": ""} for record in records}
        (args.output / name / "ground_truth.template.json").write_text(
            json.dumps(template, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "source_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "filename", "source_file", "dataset", "license", "source_url"
        ])
        writer.writeheader()
        writer.writerows(all_records)

    print(f"\nTotal images copied: {len(all_records)}")
    print(f"Source manifest: {manifest_path}")
    print("Next: manually fill each ground_truth.template.json text field before scoring OCR accuracy.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
