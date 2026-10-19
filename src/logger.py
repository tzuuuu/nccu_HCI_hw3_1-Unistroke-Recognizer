"""Append consistent recognition results to a CSV file."""

from __future__ import annotations

import csv
from pathlib import Path

from .recognizer import RecognitionResult


RESULT_FIELDS = [
    "sample_id",
    "experiment",
    "ground_truth",
    "prediction",
    "correct",
    "n_points",
    "template_count",
    "best_angle_deg",
    "dollar_distance_raw",
    "dollar_distance_normalized",
    "hotzone_path_distance",
    "hotzone_turn_distance",
    "hotzone_distance",
    "final_distance",
    "score",
    "dollar_score",
    "runtime_ms",
    "condition",
]


def result_to_row(
    result: RecognitionResult,
    sample_id: str,
    ground_truth: str = "",
    condition: str = "recognition",
    experiment: str = "live",
) -> dict[str, object]:
    return {
        "sample_id": sample_id,
        "experiment": experiment,
        "ground_truth": ground_truth,
        "prediction": result.prediction,
        "correct": "" if not ground_truth else result.prediction == ground_truth,
        "n_points": result.n_points,
        "template_count": result.template_count,
        "best_angle_deg": result.best_angle_deg,
        "dollar_distance_raw": result.dollar_distance_raw,
        "dollar_distance_normalized": result.dollar_distance_normalized,
        "hotzone_path_distance": result.hotzone_path_distance,
        "hotzone_turn_distance": result.hotzone_turn_distance,
        "hotzone_distance": result.hotzone_distance,
        "final_distance": result.final_distance,
        "score": result.score,
        "dollar_score": result.dollar_score,
        "runtime_ms": result.runtime_ms,
        "condition": condition,
    }


def append_result(
    path: str | Path,
    result: RecognitionResult,
    sample_id: str,
    ground_truth: str = "",
    condition: str = "recognition",
    experiment: str = "live",
) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    needs_header = not target.exists() or target.stat().st_size == 0
    row = result_to_row(result, sample_id, ground_truth, condition, experiment)
    with target.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=RESULT_FIELDS)
        if needs_header:
            writer.writeheader()
        writer.writerow(row)
    return target
