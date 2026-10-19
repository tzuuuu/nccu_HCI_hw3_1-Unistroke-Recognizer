"""Small point type shared by geometry, Hot-Zone, and template modules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence, Union


@dataclass(frozen=True)
class Point:
    """A two-dimensional point."""

    x: float
    y: float

    def to_dict(self) -> dict[str, float]:
        return {"x": float(self.x), "y": float(self.y)}


PointLike = Union[Point, Sequence[float], Mapping[str, float]]


def as_point(value: PointLike) -> Point:
    """Convert a point, ``(x, y)`` pair, or ``{"x": ..., "y": ...}`` to Point."""

    if isinstance(value, Point):
        return value
    if isinstance(value, Mapping):
        return Point(float(value["x"]), float(value["y"]))
    if len(value) != 2:
        raise ValueError("A point must contain exactly two coordinates.")
    return Point(float(value[0]), float(value[1]))


def as_points(values: Sequence[PointLike]) -> list[Point]:
    """Convert a sequence of point-like values to a mutable list of Points."""

    return [as_point(value) for value in values]
