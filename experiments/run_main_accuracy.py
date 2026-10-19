"""Run the primary N=64, three-template accuracy evaluation."""

from __future__ import annotations

import csv

from experiments.common import (
    DIGITS,
    PROJECT_ROOT,
    load_baseline_samples,
    load_project_templates,
    replace_experiment_rows,
    run_recognitions,
    summarize,
    upsert_summary,
    write_csv,
)
from src.logger import RESULT_FIELDS


def main() -> None:
    samples = load_baseline_samples()
    templates = load_project_templates()
    rows, paired = run_recognitions(samples, templates, 64, 3, "main_accuracy")
    write_csv(PROJECT_ROOT / "results" / "main_accuracy_results.csv", rows, RESULT_FIELDS)
    replace_experiment_rows(rows)

    per_digit = []
    summaries = [summarize(paired, "main_accuracy", 64, 3)]
    matrix = {truth: {prediction: 0 for prediction in DIGITS} for truth in DIGITS}
    for digit in DIGITS:
        cases = [(sample, result) for sample, result in paired if sample.ground_truth == digit]
        correct = sum(result.prediction == digit for _sample, result in cases)
        mean_score = sum(result.score for _sample, result in cases) / len(cases)
        per_digit.append(
            {
                "digit": digit,
                "correct": correct,
                "total": len(cases),
                "accuracy": correct / len(cases),
                "mean_score": mean_score,
            }
        )
        summaries.append(
            summarize(
                cases,
                "main_accuracy",
                64,
                3,
                ground_truth=digit,
                condition="baseline",
            )
        )
    for sample, result in paired:
        matrix[sample.ground_truth][result.prediction] += 1

    write_csv(
        PROJECT_ROOT / "results" / "per_digit_accuracy.csv",
        per_digit,
        ["digit", "correct", "total", "accuracy", "mean_score"],
    )
    error_cases = []
    for sample, result in paired:
        if result.prediction == sample.ground_truth:
            continue
        error_cases.append(
            {
                "sample_id": sample.sample_id,
                "ground_truth": sample.ground_truth,
                "prediction": result.prediction,
                # Leave empty until a usable screenshot is captured for this case.
                "screenshot": "",
                "dollar_distance_raw": result.dollar_distance_raw,
                "hotzone_distance": result.hotzone_distance,
                "final_distance": result.final_distance,
                "score": result.score,
                "possible_reason": "",
            }
        )
    write_csv(
        PROJECT_ROOT / "results" / "error_cases.csv",
        error_cases,
        [
            "sample_id",
            "ground_truth",
            "prediction",
            "screenshot",
            "dollar_distance_raw",
            "hotzone_distance",
            "final_distance",
            "score",
            "possible_reason",
        ],
    )
    matrix_path = PROJECT_ROOT / "results" / "confusion_matrix_n64_t3.csv"
    matrix_path.parent.mkdir(parents=True, exist_ok=True)
    with matrix_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["ground_truth\\prediction", *DIGITS])
        for digit in DIGITS:
            writer.writerow([digit, *(matrix[digit][prediction] for prediction in DIGITS)])
    upsert_summary(summaries)
    print("Wrote main accuracy, per-digit accuracy, and 10×10 confusion matrix.")


if __name__ == "__main__":
    main()
