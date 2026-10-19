"""Combined hand-coded $1 and Hot-Zone recognizer."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from collections.abc import Sequence

from .geometry import (
    HALF_DIAGONAL,
    BestAngleResult,
    distance_at_best_angle,
    normalize_points,
    rotate_by,
)
from .hotzone import HotZoneFeatures, accumulate_hotzone_features, hotzone_distance
from .point import Point, PointLike
from .template import Template, select_templates


ALPHA = 0.8


def _clamp(value: float, lower: float, upper: float) -> float:
    return min(upper, max(lower, value))


@dataclass(frozen=True)
class RecognitionResult:
    """Prediction and component metrics for the winning template."""

    prediction: str
    template_id: str
    n_points: int
    template_count: int
    best_angle_deg: float
    dollar_distance_raw: float
    dollar_distance_normalized: float
    hotzone_path_distance: float
    hotzone_turn_distance: float
    hotzone_distance: float
    final_distance: float
    score: float
    dollar_score: float
    runtime_ms: float


@dataclass(frozen=True)
class _PreparedTemplate:
    template: Template
    normalized_points: tuple[Point, ...]
    hotzone_features: HotZoneFeatures


class Recognizer:
    """Recognizer with normalized-template and Hot-Zone caches keyed by ``(id, N)``."""

    def __init__(self, templates: Sequence[Template]) -> None:
        self.templates = tuple(templates)
        template_ids = [template.template_id for template in self.templates]
        if len(set(template_ids)) != len(template_ids):
            raise ValueError("Template IDs must be unique within a recognizer.")
        self._template_cache: dict[tuple[str, int], _PreparedTemplate] = {}

    def _prepare_template(self, template: Template, n: int) -> _PreparedTemplate:
        key = (template.template_id, n)
        prepared = self._template_cache.get(key)
        if prepared is None:
            normalized = tuple(normalize_points(template.points, n))
            prepared = _PreparedTemplate(
                template=template,
                normalized_points=normalized,
                hotzone_features=accumulate_hotzone_features(normalized),
            )
            self._template_cache[key] = prepared
        return prepared

    def prepare(self, n: int = 64, templates_per_label: int | None = None) -> None:
        """Precompute fixed template features before timing recognition runs."""

        if n < 2:
            raise ValueError("n must be at least 2.")
        for template in select_templates(self.templates, templates_per_label):
            self._prepare_template(template, n)

    def recognize(
        self,
        raw_points: Sequence[PointLike],
        n: int = 64,
        templates_per_label: int | None = None,
    ) -> RecognitionResult:
        """Recognize one raw stroke using the same N for candidate and templates."""

        if n < 2:
            raise ValueError("n must be at least 2.")
        selected = select_templates(self.templates, templates_per_label)
        if not selected:
            raise ValueError("At least one template is required for recognition.")
        counts_by_label: dict[str, int] = {}
        for template in selected:
            counts_by_label[template.label] = counts_by_label.get(template.label, 0) + 1
        selected_count_per_label = max(counts_by_label.values())

        # Template normalization is independent of the candidate and is cached.
        prepared_templates = [
            self._prepare_template(template, n) for template in selected
        ]

        started = time.perf_counter()
        candidate_base = normalize_points(raw_points, n)
        best: tuple[float, _PreparedTemplate, BestAngleResult, float, float, float] | None = None

        for prepared in prepared_templates:
            dollar_match = distance_at_best_angle(
                candidate_base, prepared.normalized_points
            )
            dollar_distance = _clamp(
                dollar_match.distance / HALF_DIAGONAL, 0.0, 1.0
            )

            # Each template can have a different best angle. Reuse that angle so
            # both distance components compare the same aligned candidate pose.
            candidate_aligned = rotate_by(candidate_base, dollar_match.angle)
            candidate_hotzone = accumulate_hotzone_features(candidate_aligned)
            hot_distance = hotzone_distance(
                candidate_hotzone, prepared.hotzone_features
            )
            final_distance = (
                ALPHA * dollar_distance + (1.0 - ALPHA) * hot_distance.distance
            )
            current = (
                final_distance,
                prepared,
                dollar_match,
                dollar_distance,
                hot_distance.path_distance,
                hot_distance.turn_distance,
            )
            if best is None or current[0] < best[0]:
                best = current

        runtime_ms = (time.perf_counter() - started) * 1000.0
        assert best is not None
        final_distance, prepared, dollar_match, dollar_norm, path_dist, turn_dist = best
        hot_dist = 0.5 * path_dist + 0.5 * turn_dist
        score = _clamp(1.0 - final_distance, 0.0, 1.0)
        return RecognitionResult(
            prediction=prepared.template.label,
            template_id=prepared.template.template_id,
            n_points=n,
            template_count=selected_count_per_label,
            best_angle_deg=math.degrees(dollar_match.angle),
            dollar_distance_raw=dollar_match.distance,
            dollar_distance_normalized=dollar_norm,
            hotzone_path_distance=path_dist,
            hotzone_turn_distance=turn_dist,
            hotzone_distance=hot_dist,
            final_distance=final_distance,
            score=score,
            dollar_score=1.0 - dollar_norm,
            runtime_ms=runtime_ms,
        )


def recognize(
    raw_points: Sequence[PointLike],
    templates: Sequence[Template],
    n: int = 64,
    templates_per_label: int | None = None,
) -> RecognitionResult:
    """Convenience API for one recognition call."""

    return Recognizer(templates).recognize(
        raw_points, n=n, templates_per_label=templates_per_label
    )
