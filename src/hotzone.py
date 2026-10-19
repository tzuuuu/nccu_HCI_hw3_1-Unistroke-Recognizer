"""Nine-zone path and direction-change accumulation features."""

from __future__ import annotations

from dataclasses import dataclass
import math
from collections.abc import Sequence

from .geometry import REFERENCE_SQUARE_SIZE, euclidean_distance
from .point import Point, PointLike, as_points


GRID_SIZE = 3
ZONE_COUNT = GRID_SIZE * GRID_SIZE
TURN_EPSILON = 1e-8
_VECTOR_EPSILON = 1e-12


@dataclass(frozen=True)
class HotZoneFeatures:
    """Normalized path and turn ratios, plus raw total turn for edge handling."""

    path_ratios: tuple[float, ...]
    turn_ratios: tuple[float, ...]
    total_turn: float


@dataclass(frozen=True)
class HotZoneDistance:
    """Hot-Zone component distances and their fixed equal-weight combination."""

    path_distance: float
    turn_distance: float
    distance: float


def zone_index(point: PointLike) -> int:
    """Return a row-major zone index for the fixed centered 3×3 grid."""

    p = as_points([point])[0]
    cell_size = REFERENCE_SQUARE_SIZE / GRID_SIZE
    column = math.floor((p.x + REFERENCE_SQUARE_SIZE / 2.0) / cell_size)
    row = math.floor((p.y + REFERENCE_SQUARE_SIZE / 2.0) / cell_size)
    column = min(GRID_SIZE - 1, max(0, column))
    row = min(GRID_SIZE - 1, max(0, row))
    return row * GRID_SIZE + column


def _normalized_ratios(values: list[float], total: float) -> tuple[float, ...]:
    if total <= _VECTOR_EPSILON:
        return tuple(0.0 for _ in range(ZONE_COUNT))
    return tuple(value / total for value in values)


def accumulate_hotzone_features(
    points: Sequence[PointLike],
) -> HotZoneFeatures:
    """Accumulate path length by segment midpoint and turns by corner zone."""

    stroke = as_points(points)
    if not stroke:
        raise ValueError("Hot-Zone features require at least one point.")

    zone_path = [0.0] * ZONE_COUNT
    total_path = 0.0
    for start, end in zip(stroke, stroke[1:]):
        length = euclidean_distance(start, end)
        midpoint = Point((start.x + end.x) / 2.0, (start.y + end.y) / 2.0)
        zone_path[zone_index(midpoint)] += length
        total_path += length

    if total_path <= _VECTOR_EPSILON:
        zone_path[zone_index(stroke[0])] = 1.0
        path_ratios = tuple(zone_path)
    else:
        path_ratios = _normalized_ratios(zone_path, total_path)

    zone_turn = [0.0] * ZONE_COUNT
    total_turn = 0.0
    for index in range(1, len(stroke) - 1):
        previous = stroke[index - 1]
        current = stroke[index]
        following = stroke[index + 1]
        first_x = current.x - previous.x
        first_y = current.y - previous.y
        second_x = following.x - current.x
        second_y = following.y - current.y
        if (
            math.hypot(first_x, first_y) <= _VECTOR_EPSILON
            or math.hypot(second_x, second_y) <= _VECTOR_EPSILON
        ):
            continue

        cross = first_x * second_y - first_y * second_x
        dot = first_x * second_x + first_y * second_y
        turn = abs(math.atan2(cross, dot))
        zone_turn[zone_index(current)] += turn
        total_turn += turn

    turn_ratios = _normalized_ratios(zone_turn, total_turn)
    return HotZoneFeatures(
        path_ratios=path_ratios,
        turn_ratios=turn_ratios,
        total_turn=total_turn,
    )


def _validate_ratios(a: tuple[float, ...], b: tuple[float, ...]) -> None:
    if len(a) != ZONE_COUNT or len(b) != ZONE_COUNT:
        raise ValueError(f"Hot-Zone feature vectors must each have {ZONE_COUNT} values.")


def hotzone_distance(
    candidate: HotZoneFeatures, template: HotZoneFeatures
) -> HotZoneDistance:
    """Compare two feature vectors using the frozen Total Variation formulas."""

    _validate_ratios(candidate.path_ratios, template.path_ratios)
    _validate_ratios(candidate.turn_ratios, template.turn_ratios)

    path_distance = 0.5 * sum(
        abs(a - b) for a, b in zip(candidate.path_ratios, template.path_ratios)
    )

    candidate_has_turn = candidate.total_turn > TURN_EPSILON
    template_has_turn = template.total_turn > TURN_EPSILON
    if not candidate_has_turn and not template_has_turn:
        turn_distance = 0.0
    elif candidate_has_turn != template_has_turn:
        turn_distance = 1.0
    else:
        turn_distance = 0.5 * sum(
            abs(a - b) for a, b in zip(candidate.turn_ratios, template.turn_ratios)
        )

    return HotZoneDistance(
        path_distance=path_distance,
        turn_distance=turn_distance,
        distance=0.5 * path_distance + 0.5 * turn_distance,
    )
