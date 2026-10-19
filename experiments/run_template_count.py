"""Compare nested T01, T01–T02, and T01–T03 template subsets."""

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
    for count in (1, 2, 3):
        rows, paired = run_recognitions(samples, templates, 64, count, "template_count")
        raw_rows.extend(rows)
        summaries.append(summarize(paired, "template_count", 64, count))
        for digit in "0123456789":
            digit_cases = [pair for pair in paired if pair[0].ground_truth == digit]
            summaries.append(
                summarize(
                    digit_cases,
                    "template_count",
                    64,
                    count,
                    ground_truth=digit,
                    condition="baseline",
                )
            )
    write_csv(PROJECT_ROOT / "results" / "template_count_results.csv", raw_rows, RESULT_FIELDS)
    replace_experiment_rows(raw_rows)
    upsert_summary(summaries)
    print(f"Wrote {len(raw_rows)} recognition rows across template counts 1, 2, 3.")


if __name__ == "__main__":
    main()
