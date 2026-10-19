"""Hand-coded geometry and $1 path-matching operations."""

from __future__ import annotations

from dataclasses import dataclass
import math
from collections.abc import Sequence

from .point import Point, PointLike, as_points


REFERENCE_SQUARE_SIZE = 250.0
HALF_DIAGONAL = 0.5 * math.sqrt(
    REFERENCE_SQUARE_SIZE**2 + REFERENCE_SQUARE_SIZE**2
)
ANGLE_RANGE = math.radians(45.0)
ANGLE_PRECISION = math.radians(2.0)
_EPSILON = 1e-12


@dataclass(frozen=True)
class BestAngleResult:
    """Minimum path distance and the candidate rotation that produced it."""

    distance: float
    angle: float


def _coerce_non_empty(points: Sequence[PointLike]) -> list[Point]:
    result = as_points(points)
    if not result:
        raise ValueError("A stroke must contain at least one point.")
    return result


def euclidean_distance(p1: PointLike, p2: PointLike) -> float:
    """Return the Euclidean distance between two points without array helpers."""

    a = as_points([p1])[0]
    b = as_points([p2])[0]
    dx = b.x - a.x
    dy = b.y - a.y
    return math.sqrt(dx * dx + dy * dy)


def path_length(points: Sequence[PointLike]) -> float:
    """Sum the Euclidean lengths of adjacent stroke segments."""

    stroke = _coerce_non_empty(points)
    return sum(euclidean_distance(stroke[i - 1], stroke[i]) for i in range(1, len(stroke)))


def resample(points: Sequence[PointLike], n: int) -> list[Point]:
    """Resample a stroke to exactly ``n`` points at equal path-length intervals."""

    if n < 2:
        raise ValueError("The resampled point count must be at least 2.")
    stroke = _coerce_non_empty(points)
    if len(stroke) == 1:
        return [stroke[0]] * n

    segments: list[tuple[Point, Point, float]] = []
    cumulative = [0.0]
    for start, end in zip(stroke, stroke[1:]):
        length = euclidean_distance(start, end)
        if length <= _EPSILON:
            continue
        segments.append((start, end, length))
        cumulative.append(cumulative[-1] + length)

    total_length = cumulative[-1]
    if total_length <= _EPSILON:
        return [stroke[0]] * n

    interval = total_length / (n - 1)
    result = [stroke[0]]
    segment_index = 0

    for point_index in range(1, n - 1):
        target_distance = point_index * interval
        while (
            segment_index < len(segments) - 1
            and target_distance > cumulative[segment_index + 1]
        ):
            segment_index += 1

        start, end, segment_length = segments[segment_index]
        distance_into_segment = target_distance - cumulative[segment_index]
        fraction = min(1.0, max(0.0, distance_into_segment / segment_length))
        result.append(
            Point(
                start.x + fraction * (end.x - start.x),
                start.y + fraction * (end.y - start.y),
            )
        )

    result.append(stroke[-1])
    if len(result) < n:
        result.extend([stroke[-1]] * (n - len(result)))
    return result[:n]


def centroid(points: Sequence[PointLike]) -> Point:
    """Return the arithmetic mean of a stroke's coordinates."""

    stroke = _coerce_non_empty(points)
    count = len(stroke)
    return Point(
        sum(point.x for point in stroke) / count,
        sum(point.y for point in stroke) / count,
    )


def indicative_angle(points: Sequence[PointLike]) -> float:
    """Return the angle from the centroid to the first point, in radians."""

    stroke = _coerce_non_empty(points)
    center = centroid(stroke)
    dx = stroke[0].x - center.x
    dy = stroke[0].y - center.y
    if abs(dx) <= _EPSILON and abs(dy) <= _EPSILON:
        return 0.0
    return math.atan2(dy, dx)


def rotate_by(points: Sequence[PointLike], angle: float) -> list[Point]:
    """Rotate a stroke around its centroid by ``angle`` radians."""

    stroke = _coerce_non_empty(points)
    if angle == 0.0:
        return stroke
    center = centroid(stroke)
    cosine = math.cos(angle)
    sine = math.sin(angle)
    rotated: list[Point] = []
    for point in stroke:
        dx = point.x - center.x
        dy = point.y - center.y
        rotated.append(
            Point(
                dx * cosine - dy * sine + center.x,
                dx * sine + dy * cosine + center.y,
            )
        )
    return rotated


def scale_to_square(points: Sequence[PointLike], size: float) -> list[Point]:
    """Scale a stroke's bounding box to ``size`` by ``size``."""

    if size <= 0:
        raise ValueError("Square size must be positive.")
    stroke = _coerce_non_empty(points)
    min_x = min(point.x for point in stroke)
    max_x = max(point.x for point in stroke)
    min_y = min(point.y for point in stroke)
    max_y = max(point.y for point in stroke)
    width = max_x - min_x
    height = max_y - min_y
    scale_x = size / width if width > _EPSILON else 0.0
    scale_y = size / height if height > _EPSILON else 0.0
    return [
        Point((point.x - min_x) * scale_x, (point.y - min_y) * scale_y)
        for point in stroke
    ]


def translate_to_origin(points: Sequence[PointLike]) -> list[Point]:
    """Translate a stroke so its centroid is at ``(0, 0)``."""

    stroke = _coerce_non_empty(points)
    center = centroid(stroke)
    return [Point(point.x - center.x, point.y - center.y) for point in stroke]


def normalize_points(points: Sequence[PointLike], n: int) -> list[Point]:
    """Apply the fixed $1 normalization pipeline once to a raw stroke."""

    sampled = resample(points, n)
    angle = indicative_angle(sampled)
    aligned = rotate_by(sampled, -angle)
    scaled = scale_to_square(aligned, REFERENCE_SQUARE_SIZE)
    return translate_to_origin(scaled)


def path_distance(
    points_a: Sequence[PointLike], points_b: Sequence[PointLike]
) -> float:
    """Return the mean pointwise Euclidean distance between equal-length strokes."""

    a = _coerce_non_empty(points_a)
    b = _coerce_non_empty(points_b)
    if len(a) != len(b):
        raise ValueError("Path distance requires strokes with equal point counts.")
    return sum(euclidean_distance(p, q) for p, q in zip(a, b)) / len(a)


def distance_at_angle(
    points: Sequence[PointLike], template: Sequence[PointLike], angle: float
) -> float:
    """Rotate a candidate and measure its path distance to a template."""

    return path_distance(rotate_by(points, angle), template)


def distance_at_best_angle(
    points: Sequence[PointLike], template: Sequence[PointLike]
) -> BestAngleResult:
    """Use Golden Section Search to find the best candidate rotation."""

    candidate = _coerce_non_empty(points)
    target = _coerce_non_empty(template)
    if len(candidate) != len(target):
        raise ValueError("Best-angle matching requires equal point counts.")

    ratio = 0.5 * (math.sqrt(5.0) - 1.0)
    left = -ANGLE_RANGE
    right = ANGLE_RANGE
    x1 = ratio * left + (1.0 - ratio) * right
    x2 = (1.0 - ratio) * left + ratio * right
    f1 = distance_at_angle(candidate, target, x1)
    f2 = distance_at_angle(candidate, target, x2)

    while abs(right - left) > ANGLE_PRECISION:
        if f1 < f2:
            right = x2
            x2 = x1
            f2 = f1
            x1 = ratio * left + (1.0 - ratio) * right
            f1 = distance_at_angle(candidate, target, x1)
        else:
            left = x1
            x1 = x2
            f1 = f2
            x2 = (1.0 - ratio) * left + ratio * right
            f2 = distance_at_angle(candidate, target, x2)

    midpoint = 0.5 * (left + right)
    candidates = [
        (x1, f1),
        (x2, f2),
        (midpoint, distance_at_angle(candidate, target, midpoint)),
        (0.0, distance_at_angle(candidate, target, 0.0)),
    ]
    best_angle, best_distance = min(candidates, key=lambda item: item[1])
    return BestAngleResult(distance=best_distance, angle=best_angle)
