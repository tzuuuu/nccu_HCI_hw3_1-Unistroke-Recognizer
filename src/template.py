"""Template model and JSON persistence helpers."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from collections.abc import Iterable, Mapping

from .point import Point, as_points


@dataclass(frozen=True)
class Template:
    """A labeled raw-stroke template."""

    template_id: str
    label: str
    points: tuple[Point, ...]

    def __post_init__(self) -> None:
        if not self.template_id:
            raise ValueError("template_id cannot be empty.")
        if not self.label:
            raise ValueError("label cannot be empty.")
        object.__setattr__(self, "points", tuple(as_points(self.points)))
        if not self.points:
            raise ValueError("A template must contain at least one point.")

    def to_dict(self) -> dict[str, object]:
        return {
            "template_id": self.template_id,
            "label": self.label,
            "points": [point.to_dict() for point in self.points],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> Template:
        raw_points = data.get("points")
        if not isinstance(raw_points, list):
            raise ValueError("Template JSON must contain a points array.")
        return cls(
            template_id=str(data["template_id"]),
            label=str(data["label"]),
            points=tuple(as_points(raw_points)),
        )


def save_template(template: Template, path: str | Path) -> Path:
    """Save one template as UTF-8 JSON, creating parent directories as needed."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(template.to_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return target


def load_template(path: str | Path) -> Template:
    """Load a template JSON file."""

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise ValueError("Template JSON must contain an object.")
    return Template.from_dict(data)


def load_templates(path: str | Path) -> list[Template]:
    """Load one template JSON file or all JSON templates under a directory."""

    source = Path(path)
    if source.is_file():
        return [load_template(source)]
    if not source.is_dir():
        raise FileNotFoundError(source)
    return [load_template(file) for file in sorted(source.rglob("*.json"))]


def _template_order_key(template: Template) -> tuple[int, int | str, str]:
    match = re.search(r"(?:^|[_-])T(\d+)$", template.template_id)
    if match:
        return (0, int(match.group(1)), template.template_id)
    return (1, template.template_id.casefold(), template.template_id)


def select_templates(
    templates: Iterable[Template], templates_per_label: int | None = None
) -> list[Template]:
    """Select nested T01, T02, ... subsets independently for each label."""

    if templates_per_label is not None and templates_per_label < 1:
        raise ValueError("templates_per_label must be at least 1 when provided.")
    grouped: dict[str, list[Template]] = {}
    for template in templates:
        grouped.setdefault(template.label, []).append(template)

    selected: list[Template] = []
    for label in sorted(grouped):
        ordered = sorted(grouped[label], key=_template_order_key)
        if templates_per_label is not None:
            ordered = ordered[:templates_per_label]
        selected.extend(ordered)
    return selected
