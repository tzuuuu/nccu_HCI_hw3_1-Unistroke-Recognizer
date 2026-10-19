"""Compare the frozen N settings on the same 50 baseline strokes."""

from __future__ import annotations

from experiments.common import (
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
    raw_rows = []
    summaries = []
    for n in (32, 64, 128):
        rows, paired = run_recognitions(samples, templates, n, 3, "n_experiment")
        raw_rows.extend(rows)
        summaries.append(summarize(paired, "n_experiment", n, 3))
        for digit in "0123456789":
            digit_cases = [pair for pair in paired if pair[0].ground_truth == digit]
            summaries.append(
                summarize(
                    digit_cases,
                    "n_experiment",
                    n,
                    3,
                    ground_truth=digit,
                    condition="baseline",
                )
            )
    write_csv(PROJECT_ROOT / "results" / "n_experiment_results.csv", raw_rows, RESULT_FIELDS)
    replace_experiment_rows(raw_rows)
    upsert_summary(summaries)
    print(f"Wrote {len(raw_rows)} recognition rows across N=32, 64, 128.")


if __name__ == "__main__":
    main()
