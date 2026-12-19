"""Benchmark OCR latency and, optionally, text accuracy on local screenshots.

Usage:
    python scripts/benchmark_ocr.py shots/ --expected expectations.json --repeat 2

The optional expectations file maps a filename to a list of substrings that must
appear in ``full_text``, e.g.::

    {
      "match_01.png": ["FINAL SCORE", "StakeArena 2 - 1 Rivals"]
    }

Settings are read from the normal ``.env`` file so the benchmark measures the
configuration you actually run in production.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import re
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import Settings  # noqa: E402
from app.ocr_service import (  # noqa: E402
    PaddleOcrService,
    build_full_text,
    drop_duplicate_lines,
    order_lines,
)

_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def _edit_distance(left: list[str] | str, right: list[str] | str) -> int:
    """Levenshtein distance using O(min(n, m)) memory."""
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for i, left_item in enumerate(left, start=1):
        current = [i]
        for j, right_item in enumerate(right, start=1):
            current.append(min(
                current[j - 1] + 1,
                previous[j] + 1,
                previous[j - 1] + (left_item != right_item),
            ))
        previous = current
    return previous[-1]


def _normalise_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.casefold()).strip()


def text_metrics(expected: str, actual: str) -> dict[str, float | int]:
    """Return character/word error rates and exact normalized match."""
    expected_norm = _normalise_text(expected)
    actual_norm = _normalise_text(actual)
    char_errors = _edit_distance(expected_norm, actual_norm)
    expected_words = expected_norm.split()
    actual_words = actual_norm.split()
    word_errors = _edit_distance(expected_words, actual_words)
    return {
        "cer": round(char_errors / max(1, len(expected_norm)), 4),
        "wer": round(word_errors / max(1, len(expected_words)), 4),
        "exact_match": int(expected_norm == actual_norm),
        "char_errors": char_errors,
        "word_errors": word_errors,
    }


def _collect_images(inputs: list[Path]) -> list[Path]:
    paths: list[Path] = []
    for item in inputs:
        if item.is_dir():
            paths.extend(path for path in sorted(item.iterdir()) if path.suffix.lower() in _IMAGE_SUFFIXES)
        elif item.is_file():
            paths.append(item)
        else:
            print(f"warning: skipping missing path {item}", file=sys.stderr)
    return paths


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path, help="PNG/JPG files or directories")
    parser.add_argument("--expected", type=Path, help="Legacy JSON file of required substrings per filename")
    parser.add_argument("--ground-truth", type=Path, help="JSON mapping filenames to full verified OCR text, or {\"text\": ...}")
    parser.add_argument("--repeat", type=int, default=1, help="scans per image (default: 1)")
    args = parser.parse_args()

    if args.repeat < 1:
        parser.error("--repeat must be at least 1")

    expectations: dict[str, list[str]] = {}
    if args.expected is not None:
        loaded = json.loads(args.expected.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            parser.error("--expected must contain a JSON object")
        expectations = {
            str(key): [str(token) for token in value]
            for key, value in loaded.items()
            if isinstance(value, list)
        }

    ground_truth: dict[str, str] = {}
    if args.ground_truth is not None:
        loaded_gt = json.loads(args.ground_truth.read_text(encoding="utf-8"))
        if not isinstance(loaded_gt, dict):
            parser.error("--ground-truth must contain a JSON object")
        for filename, value in loaded_gt.items():
            if isinstance(value, str):
                ground_truth[str(filename)] = value
            elif isinstance(value, dict) and isinstance(value.get("text"), str):
                if value["text"].strip():
                    ground_truth[str(filename)] = value["text"]

    paths = _collect_images(args.images)
    if not paths:
        parser.error("no PNG/JPG images found")

    settings = Settings()
    service = PaddleOcrService(settings)
    service.initialize()

    records: list[dict[str, object]] = []
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            print(f"warning: could not decode {path}", file=sys.stderr)
            continue

        lines: list = []
        durations: list[float] = []
        for _ in range(args.repeat):
            started = time.perf_counter()
            lines = service.scan(image, width=image.shape[1], height=image.shape[0])
            durations.append((time.perf_counter() - started) * 1000)

        ordered = order_lines(drop_duplicate_lines(lines))
        full_text = build_full_text(ordered)
        required = expectations.get(path.name, [])
        matched = sum(token.lower() in full_text.lower() for token in required)
        metrics = text_metrics(ground_truth[path.name], full_text) if path.name in ground_truth else None

        records.append(
            {
                "file": path.name,
                "width": image.shape[1],
                "height": image.shape[0],
                "lines": len(ordered),
                "avg_ms": round(sum(durations) / len(durations), 2),
                "matched_tokens": matched,
                "required_tokens": len(required),
                "full_text": full_text,
                "ground_truth_metrics": metrics,
            }
        )

    summary: dict[str, object] = {
        "engine": service.version,
        "language": settings.ocr_lang,
        "min_confidence": settings.ocr_min_confidence,
        "rec_score_thresh": settings.ocr_text_rec_score_thresh,
        "images": len(records),
        "avg_ms": round(sum(float(r["avg_ms"]) for r in records) / len(records), 2),
        "records": records,
    }
    if ground_truth:
        measured = [r["ground_truth_metrics"] for r in records if r["ground_truth_metrics"] is not None]
        summary["ground_truth_images_scored"] = len(measured)
        summary["average_cer"] = round(sum(float(m["cer"]) for m in measured) / len(measured), 4) if measured else None
        summary["average_wer"] = round(sum(float(m["wer"]) for m in measured) / len(measured), 4) if measured else None
        summary["exact_match_rate"] = round(sum(int(m["exact_match"]) for m in measured) / len(measured), 4) if measured else None
    if expectations:
        matched = sum(int(r["matched_tokens"]) for r in records)
        required = sum(int(r["required_tokens"]) for r in records)
        summary["token_accuracy"] = round(matched / required, 4) if required else None

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
