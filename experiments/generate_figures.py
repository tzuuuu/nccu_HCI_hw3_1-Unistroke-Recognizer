"""Generate the required figures from experiment summary CSV files."""

from __future__ import annotations

import csv
from pathlib import Path

from experiments.common import PROJECT_ROOT


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing {path.relative_to(PROJECT_ROOT)}; run its experiment first.")
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise SystemExit("Install matplotlib with `python3.12 -m pip install matplotlib` to generate figures.") from error
    return plt


def main() -> None:
    plt = _pyplot()
    results_dir = PROJECT_ROOT / "results"
    figures_dir = results_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    summaries = _read_csv(results_dir / "summary.csv")

    n_rows = [
        row
        for row in summaries
        if row["experiment"] == "n_experiment" and not row["ground_truth"]
    ]
    if n_rows:
        n_rows.sort(key=lambda row: int(row["n_points"]))
        n_values = [int(row["n_points"]) for row in n_rows]
        accuracies = [float(row["accuracy"]) * 100.0 for row in n_rows]
        runtimes = [float(row["mean_runtime_ms"]) for row in n_rows]
        for values, ylabel, filename, title in (
            (accuracies, "Accuracy (%)", "N_vs_Accuracy.png", "N vs Accuracy"),
            (runtimes, "Mean runtime (ms)", "N_vs_Runtime.png", "N vs Runtime"),
        ):
            fig, axis = plt.subplots(figsize=(6.4, 4.2))
            axis.plot(n_values, values, marker="o", linewidth=2)
            axis.set_xticks(n_values)
            axis.set_xlabel("Sampling points (N)")
            axis.set_ylabel(ylabel)
            axis.set_title(title)
            axis.grid(True, alpha=0.3)
            fig.tight_layout()
            fig.savefig(figures_dir / filename, dpi=160)
            plt.close(fig)

    matrix_path = results_dir / "confusion_matrix_n64_t3.csv"
    if matrix_path.exists():
        with matrix_path.open("r", encoding="utf-8", newline="") as stream:
            matrix_rows = list(csv.reader(stream))
        labels = matrix_rows[0][1:]
        matrix = [[int(value) for value in row[1:]] for row in matrix_rows[1:]]
        fig, axis = plt.subplots(figsize=(7.2, 6.4))
        image = axis.imshow(matrix, cmap="Blues")
        axis.set_xticks(range(len(labels)), labels)
        axis.set_yticks(range(len(labels)), labels)
        axis.set_xlabel("Prediction")
        axis.set_ylabel("Ground truth")
        axis.set_title("Confusion Matrix — N=64, T=3")
        for row_index, row in enumerate(matrix):
            for column_index, value in enumerate(row):
                axis.text(column_index, row_index, str(value), ha="center", va="center")
        fig.colorbar(image, ax=axis, label="Stroke count")
        fig.tight_layout()
        fig.savefig(figures_dir / "Confusion_Matrix_N64_T3.png", dpi=160)
        plt.close(fig)

    per_digit_path = results_dir / "per_digit_accuracy.csv"
    if per_digit_path.exists():
        rows = _read_csv(per_digit_path)
        fig, axis = plt.subplots(figsize=(7.2, 4.2))
        digits = [row["digit"] for row in rows]
        values = [float(row["accuracy"]) * 100.0 for row in rows]
        axis.bar(digits, values, color="#4472c4")
        axis.set_ylim(0, 100)
        axis.set_xlabel("Digit")
        axis.set_ylabel("Accuracy (%)")
        axis.set_title("Per-digit Accuracy — N=64, T=3")
        axis.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(figures_dir / "Per_Digit_Accuracy.png", dpi=160)
        plt.close(fig)

    template_rows = [
        row
        for row in summaries
        if row["experiment"] == "template_count" and not row["ground_truth"]
    ]
    if template_rows:
        template_rows.sort(key=lambda row: int(row["template_count"]))
        counts = [int(row["template_count"]) for row in template_rows]
        values = [float(row["accuracy"]) * 100.0 for row in template_rows]
        fig, axis = plt.subplots(figsize=(6.4, 4.2))
        axis.plot(counts, values, marker="o", linewidth=2)
        axis.set_xticks(counts)
        axis.set_xlabel("Templates per digit")
        axis.set_ylabel("Accuracy (%)")
        axis.set_title("Template Count vs Accuracy")
        axis.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(figures_dir / "Template_Count_vs_Accuracy.png", dpi=160)
        plt.close(fig)

    rotation_rows = [row for row in summaries if row["experiment"] == "rotation"]
    if rotation_rows:
        digits = sorted({row["ground_truth"] for row in rotation_rows})
        conditions = ("normal", "rotated")
        fig, axis = plt.subplots(figsize=(7.2, 4.2))
        width = 0.36
        for offset, condition in enumerate(conditions):
            values = []
            for digit in digits:
                match = next(
                    row
                    for row in rotation_rows
                    if row["ground_truth"] == digit and row["condition"] == condition
                )
                values.append(float(match["accuracy"]) * 100.0)
            positions = [index + (offset - 0.5) * width for index in range(len(digits))]
            axis.bar(positions, values, width=width, label=condition.title())
        axis.set_xticks(range(len(digits)), digits)
        axis.set_ylim(0, 100)
        axis.set_xlabel("Digit")
        axis.set_ylabel("Accuracy (%)")
        axis.set_title("Normal vs Rotated Accuracy")
        axis.legend()
        axis.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(figures_dir / "Rotation_Normal_vs_Rotated.png", dpi=160)
        plt.close(fig)

    print(f"Figures saved under {figures_dir}.")


if __name__ == "__main__":
    main()
