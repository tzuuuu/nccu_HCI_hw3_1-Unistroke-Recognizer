# HW3 — $1 Unistroke Recognizer + Hot Zone

This repository implements a hand-coded $1 Unistroke Recognizer with nine Hot Zones for Palm Graffiti digits 0–9.

## Current milestone

The core recognizer, Tkinter collection interface, and experiment runners are implemented. The required 30 templates, 50 baseline strokes, and 9 rotated strokes have been collected. All four planned experiments have been run, and the result tables and figures are available under `results/`.

## Requirements

- Python 3.12
- No third-party runtime packages are required for the core recognizer.
- A Python build with Tkinter support is required to run the collection interface.
- `matplotlib` is used only to generate experiment figures.

Install the optional figure dependency with:

```bash
python3.12 -m pip install -r requirements.txt
```

## Run the interface

```bash
python3.12 -m src.app
```

The interface stores raw template points under `templates/`, raw test points under `test_samples/`, recognition records under `results/raw_results.csv`, and requested screenshots under `screenshots/strokes/`. The rotated condition records the intended angle; the user draws the rotated stroke directly.

## Run the core tests

```bash
python3.12 -m unittest discover -s tests -v
```

## Run the experiments

Collect all 30 templates, 50 baseline strokes, and 9 rotated strokes in the interface first. Then run:

```bash
python3.12 -m experiments.run_n_experiment
python3.12 -m experiments.run_main_accuracy
python3.12 -m experiments.run_template_count
python3.12 -m experiments.run_rotation_test
python3.12 -m experiments.generate_figures
```

The experiment runners validate required sample IDs and replace their own rows in `results/raw_results.csv` when rerun. Figures are written to `results/figures/`.

## Frozen experiment settings

- Reference square: 250 × 250
- Hot Zones: 3 × 3
- Sampling counts: 32, 64, and 128
- `$1` weight (`alpha`): 0.8
- Templates per digit: 3
- Baseline test strokes per digit: 5
- Rotation digits: 2, 3, and 5

The final recognition distance combines the normalized `$1` path distance and the Hot-Zone distance. Hot-Zone features are computed after the `$1` best-angle alignment for each candidate-template pair.
