"""Compare baseline and user-drawn rotated strokes for digits 2, 3, and 5."""

from __future__ import annotations

from experiments.common import (
    PROJECT_ROOT,
    load_project_templates,
    replace_experiment_rows,
    run_recognitions,
    summarize,
    upsert_summary,
    write_csv,
)
from src.logger import RESULT_FIELDS
from src.sample import load_samples


DIGITS = ("2", "3", "5")


def _select_rotation_samples() -> list:
    baseline = load_samples(PROJECT_ROOT / "test_samples" / "baseline")
    rotated = load_samples(PROJECT_ROOT / "test_samples" / "rotated")
    selected_baseline = [
        sample
        for sample in baseline
        if sample.ground_truth in DIGITS
        and sample.sample_id in {f"{sample.ground_truth}_S0{index}" for index in range(1, 4)}
    ]
    selected_rotated = [
        sample
        for sample in rotated
        if sample.ground_truth in DIGITS
        and sample.sample_id in {f"{sample.ground_truth}_R0{index}" for index in range(1, 4)}
    ]
    if len(selected_baseline) != 9 or len(selected_rotated) != 9:
        raise ValueError(
            "Rotation test needs baseline S01–S03 and rotated R01–R03 for digits 2, 3, and 5."
        )
    if any(sample.condition != "baseline" for sample in selected_baseline):
        raise ValueError("Normal rotation-test samples must have condition='baseline'.")
    if any(sample.condition != "rotated_clockwise" for sample in selected_rotated):
        raise ValueError("Rotated samples must have condition='rotated_clockwise'.")
    return sorted(
        [*selected_baseline, *selected_rotated],
        key=lambda sample: (sample.ground_truth, sample.sample_id),
    )


def main() -> None:
    samples = _select_rotation_samples()
    templates = load_project_templates()
    rows, paired = run_recognitions(samples, templates, 64, 3, "rotation")
    write_csv(PROJECT_ROOT / "results" / "rotation_results.csv", rows, RESULT_FIELDS)
    replace_experiment_rows(rows)

    summaries = []
    table_rows = []
    for digit in DIGITS:
        for condition, label in (("baseline", "normal"), ("rotated_clockwise", "rotated")):
            cases = [
                pair
                for pair in paired
                if pair[0].ground_truth == digit and pair[0].condition == condition
            ]
            summary = summarize(
                cases,
                "rotation",
                64,
                3,
                ground_truth=digit,
                condition=label,
            )
            summaries.append(summary)
            table_rows.append(
                {
                    "digit": digit,
                    "condition": label,
                    "correct": summary["correct"],
                    "total": summary["total"],
                    "accuracy": summary["accuracy"],
                    "mean_score": summary["mean_score"],
                }
            )
    write_csv(
        PROJECT_ROOT / "results" / "rotation_summary.csv",
        table_rows,
        ["digit", "condition", "correct", "total", "accuracy", "mean_score"],
    )
    upsert_summary(summaries)
    print("Wrote normal-versus-rotated results for digits 2, 3, and 5.")


if __name__ == "__main__":
    main()
