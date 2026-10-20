"""Render raw template and test-stroke JSON files as canvas-sized PNGs."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CANVAS_WIDTH = 540
CANVAS_HEIGHT = 400
RENDER_DPI = 100
STROKE_COLOR = "#17202a"
STROKE_WIDTH_PX = 3


def _read_points(path: Path) -> tuple[list[float], list[float]]:
    data: Any = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("points"), list):
        raise ValueError(f"{path}: expected a JSON object with a points array")

    points = data["points"]
    if not points:
        raise ValueError(f"{path}: the points array is empty")

    xs: list[float] = []
    ys: list[float] = []
    for index, point in enumerate(points):
        if not isinstance(point, dict) or "x" not in point or "y" not in point:
            raise ValueError(f"{path}: point {index} must contain x and y")
        x = float(point["x"])
        y = float(point["y"])
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError(f"{path}: point {index} contains a non-finite coordinate")
        xs.append(x)
        ys.append(y)
    return xs, ys


def _render_stroke(json_path: Path) -> Path:
    xs, ys = _read_points(json_path)
    png_path = json_path.with_suffix(".png")

    figure = plt.figure(
        figsize=(CANVAS_WIDTH / RENDER_DPI, CANVAS_HEIGHT / RENDER_DPI),
        dpi=RENDER_DPI,
        facecolor="white",
    )
    axis = figure.add_axes((0, 0, 1, 1), facecolor="white")
    axis.set_xlim(-0.5, CANVAS_WIDTH - 0.5)
    axis.set_ylim(CANVAS_HEIGHT - 0.5, -0.5)
    axis.set_axis_off()
    axis.plot(
        xs,
        ys,
        color=STROKE_COLOR,
        linewidth=STROKE_WIDTH_PX * 72 / RENDER_DPI,
        solid_capstyle="round",
        solid_joinstyle="round",
        antialiased=True,
        marker="o",
        markevery=[0],
        markersize=4 * 72 / RENDER_DPI,
        markerfacecolor=STROKE_COLOR,
        markeredgewidth=0,
    )
    figure.savefig(png_path, dpi=RENDER_DPI, facecolor="white", edgecolor="white")
    plt.close(figure)
    return png_path


def main() -> None:
    json_paths = sorted(
        path
        for root_name in ("templates", "test_samples")
        for path in (PROJECT_ROOT / root_name).rglob("*.json")
    )
    if not json_paths:
        raise SystemExit("No JSON stroke files found under templates/ or test_samples/.")

    for json_path in json_paths:
        _render_stroke(json_path)

    print(f"Rendered {len(json_paths)} stroke PNGs alongside their JSON files.")


if __name__ == "__main__":
    main()
