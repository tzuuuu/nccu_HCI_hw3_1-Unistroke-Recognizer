"""Raw test-stroke model and JSON persistence helpers."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from collections.abc import Mapping

from .point import Point, as_points


@dataclass(frozen=True)
class StrokeSample:
    sample_id: str
    ground_truth: str
    condition: str
    points: tuple[Point, ...]
    target_rotation_deg: float | None = None

    def __post_init__(self) -> None:
        if not self.sample_id:
            raise ValueError("sample_id cannot be empty.")
        if not self.ground_truth:
            raise ValueError("ground_truth cannot be empty.")
        object.__setattr__(self, "points", tuple(as_points(self.points)))
        if not self.points:
            raise ValueError("A test sample must contain at least one point.")

    def to_dict(self) -> dict[str, object]:
        data: dict[str, object] = {
            "sample_id": self.sample_id,
            "ground_truth": self.ground_truth,
            "condition": self.condition,
            "points": [point.to_dict() for point in self.points],
        }
        if self.target_rotation_deg is not None:
            data["target_rotation_deg"] = float(self.target_rotation_deg)
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> StrokeSample:
        raw_points = data.get("points")
        if not isinstance(raw_points, list):
            raise ValueError("Sample JSON must contain a points array.")
        rotation = data.get("target_rotation_deg")
        return cls(
            sample_id=str(data["sample_id"]),
            ground_truth=str(data["ground_truth"]),
            condition=str(data["condition"]),
            points=tuple(as_points(raw_points)),
            target_rotation_deg=None if rotation is None else float(rotation),
        )


def save_sample(sample: StrokeSample, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(sample.to_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return target


def load_sample(path: str | Path) -> StrokeSample:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise ValueError("Sample JSON must contain an object.")
    return StrokeSample.from_dict(data)


def load_samples(path: str | Path) -> list[StrokeSample]:
    source = Path(path)
    if source.is_file():
        return [load_sample(source)]
    if not source.is_dir():
        raise FileNotFoundError(source)
    return [load_sample(file) for file in sorted(source.rglob("*.json"))]
