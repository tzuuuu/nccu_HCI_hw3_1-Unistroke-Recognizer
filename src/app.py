"""Tkinter stroke collection and recognition interface."""

from __future__ import annotations

from datetime import datetime
import math
from pathlib import Path
import subprocess
import tkinter as tk
from tkinter import messagebox, ttk

from .geometry import REFERENCE_SQUARE_SIZE, normalize_points, rotate_by
from .hotzone import GRID_SIZE, ZONE_COUNT, accumulate_hotzone_features
from .logger import append_result
from .point import Point
from .recognizer import Recognizer
from .sample import StrokeSample, save_sample
from .template import Template, load_templates, save_template


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DIGITS = tuple(str(digit) for digit in range(10))


class RecognizerApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("HW3 — $1 + Hot Zone Recognizer")
        self.root.minsize(900, 620)

        self.mode_var = tk.StringVar(value="Template Collection")
        self.digit_var = tk.StringVar(value="0")
        self.index_var = tk.StringVar(value="1")
        self.condition_var = tk.StringVar(value="baseline")
        self.rotation_var = tk.StringVar(value="25")
        self.n_var = tk.StringVar(value="64")
        self.template_count_var = tk.StringVar(value="3")
        self.status_var = tk.StringVar(value="Draw one stroke on the canvas.")
        self.result_var = tk.StringVar(value="Prediction: —")
        self.metrics_var = tk.StringVar(value="Score: —")

        self.points: list[Point] = []
        self._last_point: Point | None = None
        self._recognizer: Recognizer | None = None
        self._recognizer_templates: tuple[Template, ...] = ()

        self._build_layout()
        self.condition_var.trace_add("write", self._on_condition_change)
        self._refresh_mode()

    def _build_layout(self) -> None:
        outer = ttk.Frame(self.root, padding=10)
        outer.pack(fill="both", expand=True)

        controls = ttk.Frame(outer, padding=(0, 0, 12, 0))
        controls.pack(side="left", fill="y")
        work_area = ttk.Frame(outer)
        work_area.pack(side="left", fill="both", expand=True)

        ttk.Label(controls, text="Mode").grid(row=0, column=0, sticky="w")
        self.mode_box = ttk.Combobox(
            controls,
            textvariable=self.mode_var,
            values=("Template Collection", "Test Stroke Collection", "Recognition"),
            state="readonly",
            width=25,
        )
        self.mode_box.grid(row=1, column=0, sticky="ew", pady=(2, 10))
        self.mode_box.bind("<<ComboboxSelected>>", lambda _event: self._refresh_mode())

        self.digit_row = self._combobox_row(
            controls, 2, "Digit label", self.digit_var, DIGITS
        )
        self.index_row = self._combobox_row(
            controls, 3, "Index", self.index_var, ("1", "2", "3")
        )
        self.condition_row = self._combobox_row(
            controls, 4, "Condition", self.condition_var, ("baseline", "rotated")
        )

        rotation_label = ttk.Label(controls, text="Target rotation (°)")
        rotation_label.grid(row=6, column=0, sticky="w")
        self.rotation_box = ttk.Combobox(
            controls,
            textvariable=self.rotation_var,
            values=tuple(str(value) for value in range(20, 31)),
            state="readonly",
            width=25,
        )
        self.rotation_box.grid(row=7, column=0, sticky="ew", pady=(2, 10))
        self.rotation_label = rotation_label

        self.n_row = self._combobox_row(
            controls, 8, "N points", self.n_var, ("32", "64", "128")
        )
        self.template_count_row = self._combobox_row(
            controls, 10, "Templates / digit", self.template_count_var, ("1", "2", "3")
        )

        ttk.Separator(controls).grid(row=12, column=0, sticky="ew", pady=8)
        self.save_button = ttk.Button(controls, text="Save stroke", command=self.save_current_stroke)
        self.save_button.grid(row=13, column=0, sticky="ew", pady=3)
        self.recognize_button = ttk.Button(
            controls, text="Recognize", command=self.recognize_current_stroke
        )
        self.recognize_button.grid(row=14, column=0, sticky="ew", pady=3)
        ttk.Button(controls, text="Save screenshot", command=self.save_screenshot).grid(
            row=15, column=0, sticky="ew", pady=3
        )
        ttk.Button(controls, text="Clear canvas", command=self.clear_canvas).grid(
            row=16, column=0, sticky="ew", pady=3
        )
        ttk.Label(
            controls,
            textvariable=self.status_var,
            wraplength=220,
            justify="left",
        ).grid(row=17, column=0, sticky="ew", pady=(12, 0))

        self.canvas = tk.Canvas(
            work_area,
            width=540,
            height=400,
            background="white",
            highlightthickness=1,
            highlightbackground="#aab2bd",
        )
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<ButtonPress-1>", self._on_pointer_down)
        self.canvas.bind("<B1-Motion>", self._on_pointer_move)
        self.canvas.bind("<ButtonRelease-1>", self._on_pointer_up)

        result_panel = ttk.Frame(work_area, padding=(0, 8, 0, 0))
        result_panel.pack(fill="x")
        ttk.Label(result_panel, textvariable=self.result_var, font=("TkDefaultFont", 13, "bold")).pack(
            anchor="w"
        )
        ttk.Label(result_panel, textvariable=self.metrics_var, wraplength=540).pack(anchor="w")

        self.debug_canvas = tk.Canvas(
            work_area,
            width=270,
            height=270,
            background="white",
            highlightthickness=1,
            highlightbackground="#aab2bd",
        )
        self.debug_canvas.pack(anchor="w", pady=(8, 0))

    @staticmethod
    def _combobox_row(
        parent: ttk.Frame,
        row: int,
        label: str,
        variable: tk.StringVar,
        values: tuple[str, ...],
    ) -> ttk.Frame:
        frame = ttk.Frame(parent)
        frame.grid(row=row, column=0, sticky="ew", pady=(0, 8))
        ttk.Label(frame, text=label).pack(anchor="w")
        box = ttk.Combobox(
            frame,
            textvariable=variable,
            values=values,
            state="readonly",
            width=25,
        )
        box.pack(fill="x", pady=(2, 0))
        frame.combobox = box  # type: ignore[attr-defined]
        return frame

    def _refresh_mode(self) -> None:
        mode = self.mode_var.get()
        self.condition_row.grid_remove()
        self.rotation_label.grid_remove()
        self.rotation_box.grid_remove()
        self.n_row.grid_remove()
        self.template_count_row.grid_remove()

        if mode == "Template Collection":
            self.index_row.combobox.configure(values=("1", "2", "3"))  # type: ignore[attr-defined]
            self.save_button.configure(text="Save template", state="normal")
            self.recognize_button.configure(state="disabled")
        elif mode == "Test Stroke Collection":
            self.index_row.combobox.configure(values=("1", "2", "3", "4", "5"))  # type: ignore[attr-defined]
            self.condition_row.grid()
            self.save_button.configure(text="Save test stroke", state="normal")
            self.recognize_button.configure(state="disabled")
            self._on_condition_change()
        else:
            self.index_row.combobox.configure(values=("1",))  # type: ignore[attr-defined]
            self.n_row.grid()
            self.template_count_row.grid()
            self.save_button.configure(text="Save test stroke", state="disabled")
            self.recognize_button.configure(state="normal")

    def _on_condition_change(self, *_args: object) -> None:
        self.rotation_label.grid_remove()
        self.rotation_box.grid_remove()
        if self.condition_var.get() == "rotated":
            self.rotation_label.grid()
            self.rotation_box.grid()
            self.index_row.combobox.configure(values=("1", "2", "3"))  # type: ignore[attr-defined]
        else:
            self.index_row.combobox.configure(values=("1", "2", "3", "4", "5"))  # type: ignore[attr-defined]
        valid_indices = ("1", "2", "3") if self.condition_var.get() == "rotated" else ("1", "2", "3", "4", "5")
        if self.index_var.get() not in valid_indices:
            self.index_var.set("1")

    def _on_pointer_down(self, event: tk.Event) -> None:
        point = Point(float(event.x), float(event.y))
        self.points.append(point)
        self._last_point = point
        self.canvas.create_oval(event.x - 2, event.y - 2, event.x + 2, event.y + 2, fill="#17202a", outline="")
        self.status_var.set("Drawing stroke…")

    def _on_pointer_move(self, event: tk.Event) -> None:
        point = Point(float(event.x), float(event.y))
        if self._last_point is not None:
            self.canvas.create_line(
                self._last_point.x,
                self._last_point.y,
                point.x,
                point.y,
                fill="#17202a",
                width=3,
                capstyle=tk.ROUND,
                smooth=True,
            )
        self.points.append(point)
        self._last_point = point

    def _on_pointer_up(self, _event: tk.Event) -> None:
        self._last_point = None
        if self.points:
            self.status_var.set(f"Stroke captured: {len(self.points)} raw points.")

    def clear_canvas(self) -> None:
        self.points.clear()
        self._last_point = None
        self.canvas.delete("all")
        self.debug_canvas.delete("all")
        self.result_var.set("Prediction: —")
        self.metrics_var.set("Score: —")
        self.status_var.set("Draw one stroke on the canvas.")

    def _selected_id(self) -> tuple[str, str]:
        digit = self.digit_var.get()
        index = int(self.index_var.get())
        mode = self.mode_var.get()
        if mode == "Template Collection":
            return f"{digit}_T{index:02d}", digit
        if self.condition_var.get() == "rotated":
            return f"{digit}_R{index:02d}", "rotated"
        return f"{digit}_S{index:02d}", "baseline"

    def save_current_stroke(self) -> None:
        if not self.points:
            messagebox.showwarning("No stroke", "Draw a stroke before saving.")
            return
        identity, _kind = self._selected_id()
        if self.mode_var.get() == "Template Collection":
            destination = PROJECT_ROOT / "templates" / self.digit_var.get() / f"{identity}.json"
            if destination.exists() and not messagebox.askyesno(
                "Replace template?", f"{identity} already exists. Replace it?"
            ):
                return
            save_template(Template(identity, self.digit_var.get(), tuple(self.points)), destination)
        else:
            condition = self.condition_var.get()
            destination = (
                PROJECT_ROOT
                / "test_samples"
                / condition
                / self.digit_var.get()
                / f"{identity}.json"
            )
            if destination.exists() and not messagebox.askyesno(
                "Replace sample?", f"{identity} already exists. Replace it?"
            ):
                return
            rotation = float(self.rotation_var.get()) if condition == "rotated" else None
            save_sample(
                StrokeSample(
                    sample_id=identity,
                    ground_truth=self.digit_var.get(),
                    condition="rotated_clockwise" if condition == "rotated" else "baseline",
                    points=tuple(self.points),
                    target_rotation_deg=rotation,
                ),
                destination,
            )
        self.status_var.set(f"Saved {identity} to {destination.relative_to(PROJECT_ROOT)}.")
        self.clear_canvas()

    def _load_recognizer(self) -> Recognizer:
        template_root = PROJECT_ROOT / "templates"
        templates = load_templates(template_root)
        if not templates:
            raise ValueError("No templates found. Collect templates before recognizing.")
        signature = tuple(templates)
        if self._recognizer is None or signature != self._recognizer_templates:
            self._recognizer = Recognizer(templates)
            self._recognizer_templates = signature
        return self._recognizer

    def recognize_current_stroke(self) -> None:
        if not self.points:
            messagebox.showwarning("No stroke", "Draw a stroke before recognizing.")
            return
        try:
            recognizer = self._load_recognizer()
            n = int(self.n_var.get())
            count = int(self.template_count_var.get())
            result = recognizer.recognize(self.points, n=n, templates_per_label=count)
        except (OSError, ValueError, KeyError) as error:
            messagebox.showerror("Recognition failed", str(error))
            return

        self.result_var.set(
            f"Prediction: {result.prediction}   Score: {result.score * 100:.1f}%"
        )
        self.metrics_var.set(
            f"N={result.n_points} · Templates/digit={result.template_count} · "
            f"$1={result.dollar_distance_normalized:.4f} · "
            f"Hot Zone={result.hotzone_distance:.4f} "
            f"(path {result.hotzone_path_distance:.4f}, turn {result.hotzone_turn_distance:.4f}) · "
            f"Final={result.final_distance:.4f} · "
            f"angle={result.best_angle_deg:.2f}° · {result.runtime_ms:.2f} ms"
        )
        self.status_var.set(f"Matched against {result.template_id}.")
        self._draw_hotzone_debug(self.points, n, result.best_angle_deg)

        sample_id = datetime.now().strftime("live_%Y%m%d_%H%M%S_%f")
        append_result(
            PROJECT_ROOT / "results" / "raw_results.csv",
            result,
            sample_id=sample_id,
            condition="recognition",
            experiment="live",
        )

    def _draw_hotzone_debug(self, raw_points: list[Point], n: int, angle_deg: float) -> None:
        # Recompute only for visualization; the recognizer itself normalizes the
        # candidate once and uses the pair-specific best angle for its decision.
        normalized = normalize_points(raw_points, n)
        aligned = rotate_by(normalized, math.radians(angle_deg))
        features = accumulate_hotzone_features(aligned)

        canvas = self.debug_canvas
        canvas.delete("all")
        canvas.create_text(135, 10, text="Aligned Hot-Zone features", font=("TkDefaultFont", 9, "bold"))
        size = 216.0
        margin = 27.0
        cell_size = size / GRID_SIZE
        scale = size / REFERENCE_SQUARE_SIZE
        for zone in range(ZONE_COUNT):
            row, column = divmod(zone, GRID_SIZE)
            x1 = margin + column * cell_size
            y1 = margin + row * cell_size
            x2 = x1 + cell_size
            y2 = y1 + cell_size
            canvas.create_rectangle(x1, y1, x2, y2, fill="#f7f9f9", outline="#839192")
            canvas.create_text(
                (x1 + x2) / 2,
                (y1 + y2) / 2,
                text=f"Z{zone + 1}\nP {features.path_ratios[zone]:.2f}\nR {features.turn_ratios[zone]:.2f}",
                fill="#566573",
                font=("TkDefaultFont", 7),
            )
        for start, end in zip(aligned, aligned[1:]):
            x1 = margin + (start.x + REFERENCE_SQUARE_SIZE / 2.0) * scale
            y1 = margin + (start.y + REFERENCE_SQUARE_SIZE / 2.0) * scale
            x2 = margin + (end.x + REFERENCE_SQUARE_SIZE / 2.0) * scale
            y2 = margin + (end.y + REFERENCE_SQUARE_SIZE / 2.0) * scale
            canvas.create_line(x1, y1, x2, y2, fill="#c0392b", width=2)

    def save_screenshot(self) -> None:
        screenshot_dir = PROJECT_ROOT / "screenshots" / "strokes"
        screenshot_dir.mkdir(parents=True, exist_ok=True)
        identity, _kind = self._selected_id()
        suffix = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        destination = screenshot_dir / f"{identity}_{suffix}.png"
        try:
            subprocess.run(
                ["screencapture", "-x", str(destination)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
        except (FileNotFoundError, subprocess.CalledProcessError) as error:
            messagebox.showerror(
                "Screenshot unavailable",
                f"Could not capture the screen automatically. Use the system screenshot tool instead.\n\n{error}",
            )
            return
        self.status_var.set(f"Screenshot saved to {destination.relative_to(PROJECT_ROOT)}.")


def main() -> None:
    root = tk.Tk()
    RecognizerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
