"""Shared dataset validation, evaluation, and CSV helpers."""

from __future__ import annotations

import csv
from pathlib import Path
from collections.abc import Iterable, Mapping

from src.logger import RESULT_FIELDS, result_to_row
from src.recognizer import RecognitionResult, Recognizer
from src.sample import StrokeSample, load_samples
from src.template import Template, load_templates


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DIGITS = tuple(str(digit) for digit in range(10))
SUMMARY_FIELDS = [
    "experiment",
    "n_points",
    "template_count",
    "ground_truth",
    "condition",
    "correct",
    "total",
    "accuracy",
    "mean_score",
    "mean_runtime_ms",
    "error_count",
]


def load_project_templates() -> list[Template]:
    templates = load_templates(PROJECT_ROOT / "templates")
    missing = [
        digit
        for digit in DIGITS
        if sum(template.label == digit for template in templates) < 3
    ]
    if missing:
        raise ValueError(
            "Each digit needs T01, T02, and T03 before experiments run. "
            f"Insufficient templates for: {', '.join(missing)}."
        )
    expected_ids = {
        f"{digit}_T{index:02d}" for digit in DIGITS for index in range(1, 4)
    }
    found_ids = {template.template_id for template in templates}
    missing_ids = sorted(expected_ids - found_ids)
    if missing_ids:
        raise ValueError("Missing required templates: " + ", ".join(missing_ids))
    return templates


def load_baseline_samples() -> list[StrokeSample]:
    samples = load_samples(PROJECT_ROOT / "test_samples" / "baseline")
    by_digit = {digit: [] for digit in DIGITS}
    for sample in samples:
        if sample.condition != "baseline":
            raise ValueError(f"{sample.sample_id} must use condition='baseline'.")
        by_digit.setdefault(sample.ground_truth, []).append(sample)
    problems: list[str] = []
    for digit in DIGITS:
        ids = {sample.sample_id for sample in by_digit.get(digit, [])}
        expected = {f"{digit}_S{index:02d}" for index in range(1, 6)}
        if ids != expected:
            missing = sorted(expected - ids)
            extra = sorted(ids - expected)
            detail = []
            if missing:
                detail.append("missing " + ", ".join(missing))
            if extra:
                detail.append("unexpected " + ", ".join(extra))
            problems.append(f"digit {digit}: " + "; ".join(detail))
    if problems:
        raise ValueError("Baseline dataset must contain exactly 5 strokes per digit:\n" + "\n".join(problems))
    if len(samples) != 50:
        raise ValueError(f"Expected 50 baseline strokes, found {len(samples)}.")
    return sorted(samples, key=lambda sample: (sample.ground_truth, sample.sample_id))


def run_recognitions(
    samples: Iterable[StrokeSample],
    templates: list[Template],
    n: int,
    templates_per_label: int,
    experiment: str,
) -> tuple[list[dict[str, object]], list[tuple[StrokeSample, RecognitionResult]]]:
    recognizer = Recognizer(templates)
    recognizer.prepare(n, templates_per_label)
    rows: list[dict[str, object]] = []
    paired: list[tuple[StrokeSample, RecognitionResult]] = []
    for sample in samples:
        result = recognizer.recognize(
            sample.points, n=n, templates_per_label=templates_per_label
        )
        rows.append(
            result_to_row(
                result,
                sample_id=sample.sample_id,
                ground_truth=sample.ground_truth,
                condition=sample.condition,
                experiment=experiment,
            )
        )
        paired.append((sample, result))
    return rows, paired


def write_csv(path: str | Path, rows: Iterable[Mapping[str, object]], fields: list[str]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return target


def replace_experiment_rows(rows: list[dict[str, object]]) -> None:
    """Replace the same experiment's rows in the shared raw-results ledger."""

    if not rows:
        return
    target = PROJECT_ROOT / "results" / "raw_results.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    experiments = {str(row["experiment"]) for row in rows}
    existing: list[dict[str, str]] = []
    if target.exists():
        with target.open("r", encoding="utf-8", newline="") as stream:
            existing = list(csv.DictReader(stream))
    retained = [row for row in existing if row.get("experiment") not in experiments]
    write_csv(target, [*retained, *rows], RESULT_FIELDS)


def upsert_summary(rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    target = PROJECT_ROOT / "results" / "summary.csv"
    existing: list[dict[str, str]] = []
    if target.exists():
        with target.open("r", encoding="utf-8", newline="") as stream:
            existing = list(csv.DictReader(stream))
    keys = ("experiment", "n_points", "template_count", "ground_truth", "condition")
    replaced = {tuple(str(row.get(key, "")) for key in keys) for row in rows}
    retained = [
        row
        for row in existing
        if tuple(str(row.get(key, "")) for key in keys) not in replaced
    ]
    write_csv(target, [*retained, *rows], SUMMARY_FIELDS)


def summarize(
    paired: list[tuple[StrokeSample, RecognitionResult]],
    experiment: str,
    n: int,
    templates_per_label: int,
    ground_truth: str = "",
    condition: str = "baseline",
) -> dict[str, object]:
    total = len(paired)
    correct = sum(result.prediction == sample.ground_truth for sample, result in paired)
    mean_score = sum(result.score for _sample, result in paired) / total if total else 0.0
    mean_runtime = (
        sum(result.runtime_ms for _sample, result in paired) / total if total else 0.0
    )
    return {
        "experiment": experiment,
        "n_points": n,
        "template_count": templates_per_label,
        "ground_truth": ground_truth,
        "condition": condition,
        "correct": correct,
        "total": total,
        "accuracy": correct / total if total else 0.0,
        "mean_score": mean_score,
        "mean_runtime_ms": mean_runtime,
        "error_count": total - correct,
    }
