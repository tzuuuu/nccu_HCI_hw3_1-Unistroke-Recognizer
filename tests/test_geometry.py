import math
import unittest

from src.geometry import (
    centroid,
    distance_at_best_angle,
    euclidean_distance,
    normalize_points,
    path_distance,
    path_length,
    resample,
    rotate_by,
    translate_to_origin,
)
from src.point import Point


class GeometryTests(unittest.TestCase):
    def test_euclidean_distance_is_hand_calculated(self) -> None:
        self.assertEqual(euclidean_distance(Point(0, 0), Point(3, 4)), 5.0)

    def test_path_length_sums_adjacent_segments(self) -> None:
        self.assertEqual(path_length([Point(0, 0), Point(3, 4), Point(6, 4)]), 8.0)

    def test_centroid_matches_arithmetic_mean(self) -> None:
        self.assertEqual(centroid([Point(0, 0), Point(2, 4), Point(4, 2)]), Point(2, 2))

    def test_zero_degree_rotation_preserves_coordinates(self) -> None:
        points = [Point(1.25, -2.5), Point(3.0, 4.0)]
        self.assertEqual(rotate_by(points, 0.0), points)

    def test_translate_to_origin_centers_the_stroke(self) -> None:
        translated = translate_to_origin([Point(2, 2), Point(4, 4)])
        center = centroid(translated)
        self.assertAlmostEqual(center.x, 0.0)
        self.assertAlmostEqual(center.y, 0.0)

    def test_resample_returns_requested_count(self) -> None:
        points = resample([Point(0, 0), Point(10, 0), Point(10, 10)], 32)
        self.assertEqual(len(points), 32)
        self.assertEqual(points[0], Point(0, 0))
        self.assertEqual(points[-1], Point(10, 10))

    def test_zero_length_resample_is_stable(self) -> None:
        points = resample([Point(7, 9), Point(7, 9)], 8)
        self.assertEqual(points, [Point(7, 9)] * 8)

    def test_identical_path_distance_is_zero(self) -> None:
        points = [Point(0, 0), Point(1, 1), Point(2, 0)]
        self.assertEqual(path_distance(points, points), 0.0)

    def test_identical_normalized_strokes_have_zero_best_distance(self) -> None:
        raw = [Point(0, 0), Point(30, 0), Point(30, 20), Point(10, 20)]
        normalized = normalize_points(raw, 64)
        match = distance_at_best_angle(normalized, normalized)
        self.assertAlmostEqual(match.distance, 0.0, places=9)
        self.assertAlmostEqual(match.angle, 0.0, delta=math.radians(2.0))


if __name__ == "__main__":
    unittest.main()
