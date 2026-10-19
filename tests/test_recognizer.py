import math
import unittest

from src.geometry import rotate_by
from src.point import Point
from src.recognizer import Recognizer
from src.template import Template, select_templates


class RecognizerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.raw = [
            Point(0, 0),
            Point(30, 0),
            Point(30, 20),
            Point(10, 20),
            Point(10, 5),
        ]
        self.template = Template("3_T01", "3", tuple(self.raw))

    def test_identical_candidate_and_template_have_zero_component_distances(self) -> None:
        result = Recognizer([self.template]).recognize(
            self.raw, n=64, templates_per_label=1
        )
        self.assertEqual(result.prediction, "3")
        self.assertAlmostEqual(result.dollar_distance_raw, 0.0, places=8)
        self.assertAlmostEqual(result.dollar_distance_normalized, 0.0, places=8)
        self.assertAlmostEqual(result.hotzone_distance, 0.0, places=8)
        self.assertAlmostEqual(result.final_distance, 0.0, places=8)
        self.assertAlmostEqual(result.score, 1.0, places=8)
        self.assertEqual(result.n_points, 64)
        self.assertEqual(result.template_count, 1)

    def test_pairwise_best_angle_alignment_keeps_rotated_match_close(self) -> None:
        rotated = rotate_by(self.raw, math.radians(25.0))
        result = Recognizer([self.template]).recognize(
            rotated, n=64, templates_per_label=1
        )
        self.assertEqual(result.prediction, "3")
        self.assertLess(result.final_distance, 0.02)
        self.assertLessEqual(abs(result.best_angle_deg), 45.0)

    def test_template_selection_uses_nested_numeric_order(self) -> None:
        templates = [
            Template("3_T03", "3", tuple(self.raw)),
            Template("3_T01", "3", tuple(self.raw)),
            Template("3_T02", "3", tuple(self.raw)),
        ]
        selected = select_templates(templates, 2)
        self.assertEqual([item.template_id for item in selected], ["3_T01", "3_T02"])

    def test_template_cache_is_separated_by_n(self) -> None:
        recognizer = Recognizer([self.template])
        recognizer.prepare(32, 1)
        recognizer.prepare(64, 1)
        self.assertIn(("3_T01", 32), recognizer._template_cache)
        self.assertIn(("3_T01", 64), recognizer._template_cache)


if __name__ == "__main__":
    unittest.main()
