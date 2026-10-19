import math
import unittest

from src.hotzone import (
    HotZoneFeatures,
    accumulate_hotzone_features,
    hotzone_distance,
    zone_index,
)
from src.point import Point


class HotZoneTests(unittest.TestCase):
    def test_known_normalized_points_map_to_expected_zones(self) -> None:
        self.assertEqual(zone_index(Point(-100, -100)), 0)
        self.assertEqual(zone_index(Point(0, 0)), 4)
        self.assertEqual(zone_index(Point(100, 100)), 8)

    def test_center_stroke_accumulates_path_in_center_zone(self) -> None:
        features = accumulate_hotzone_features(
            [Point(-20, 0), Point(0, 0), Point(20, 0)]
        )
        self.assertAlmostEqual(features.path_ratios[4], 1.0)
        self.assertAlmostEqual(sum(features.path_ratios), 1.0)

    def test_straight_stroke_has_no_direction_change(self) -> None:
        features = accumulate_hotzone_features(
            [Point(-20, 0), Point(0, 0), Point(20, 0)]
        )
        self.assertAlmostEqual(features.total_turn, 0.0)
        self.assertEqual(features.turn_ratios, (0.0,) * 9)

    def test_right_angle_turn_accumulates_pi_over_two(self) -> None:
        features = accumulate_hotzone_features(
            [Point(-40, 0), Point(0, 0), Point(0, 40)]
        )
        self.assertAlmostEqual(features.total_turn, math.pi / 2.0)

    def test_two_straight_strokes_have_zero_turn_distance(self) -> None:
        features = accumulate_hotzone_features(
            [Point(-20, 0), Point(0, 0), Point(20, 0)]
        )
        distances = hotzone_distance(features, features)
        self.assertEqual(distances.turn_distance, 0.0)
        self.assertEqual(distances.distance, 0.0)

    def test_one_straight_and_one_turning_stroke_have_max_turn_distance(self) -> None:
        straight = accumulate_hotzone_features(
            [Point(-40, 0), Point(0, 0), Point(40, 0)]
        )
        turning = accumulate_hotzone_features(
            [Point(-40, 0), Point(0, 0), Point(0, 40)]
        )
        self.assertEqual(hotzone_distance(straight, turning).turn_distance, 1.0)

    def test_path_distance_uses_total_variation(self) -> None:
        left = HotZoneFeatures((1.0,) + (0.0,) * 8, (0.0,) * 9, 0.0)
        right = HotZoneFeatures((0.0, 1.0) + (0.0,) * 7, (0.0,) * 9, 0.0)
        distances = hotzone_distance(left, right)
        self.assertEqual(distances.path_distance, 1.0)


if __name__ == "__main__":
    unittest.main()
