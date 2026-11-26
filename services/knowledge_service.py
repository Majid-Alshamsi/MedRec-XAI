"""Disease display names and the dataset knowledge base (descriptions, medications, diets, ...).

All content comes from the knowledge base stored in the deployment bundle. Missing entries are
reported as unavailable - nothing is generated or filled in.
"""
from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass, field
from typing import Any, Iterable

UNAVAILABLE_MESSAGE = "Information not available in the current project dataset."

# Model labels are kept unchanged internally; these are display-only corrections of dataset typos.
DISEASE_DISPLAY_NAMES = {
    "(vertigo) Paroymsal  Positional Vertigo": "Vertigo (Paroxysmal Positional Vertigo)",
    "Peptic ulcer diseae": "Peptic Ulcer Disease",
    "Dimorphic hemmorhoids(piles)": "Dimorphic Hemorrhoids (Piles)",
    "Osteoarthristis": "Osteoarthritis",
    "hepatitis A": "Hepatitis A",
    "Paralysis (brain hemorrhage)": "Paralysis (Brain Hemorrhage)",
    "Chicken pox": "Chicken Pox",
    "Urinary tract infection": "Urinary Tract Infection",
    "Varicose veins": "Varicose Veins",
    "Fungal infection": "Fungal Infection",
    "Heart attack": "Heart Attack",
    "Cervical spondylosis": "Cervical Spondylosis",
    "Chronic cholestasis": "Chronic Cholestasis",
    "Alcoholic hepatitis": "Alcoholic Hepatitis",
}

# (bundle key, display title) in the order the UI presents them.
SECTIONS: tuple[tuple[str, str], ...] = (
    ("description", "Overview"),
    ("medications", "Medications"),
    ("diets", "Diet"),
    ("precautions", "Precautions"),
    ("workouts", "Workout & Lifestyle"),
)
LIST_SECTIONS = ("medications", "diets", "precautions", "workouts")


def display_name(label: str) -> str:
    if label in DISEASE_DISPLAY_NAMES:
        return DISEASE_DISPLAY_NAMES[label]
    return re.sub(r"\s+", " ", str(label)).strip()


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    if isinstance(value, str) and value.strip().lower() in {"", "nan", "none", "null", "[]"}:
        return True
    return False


def _clean_text(value: Any) -> str | None:
    if _is_missing(value):
        return None
    text = re.sub(r"\s+", " ", str(value)).strip()
    return text or None


def _clean_items(value: Any) -> list[str]:
    """Normalise a list-like field. Exported CSVs sometimes store lists as "['a', 'b']" strings."""
    if _is_missing(value):
        return []
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            try:
                value = ast.literal_eval(stripped)  # literal parsing only - never eval()
            except (ValueError, SyntaxError):
                value = [stripped.strip("[]")]
        else:
            value = [stripped]
    if not isinstance(value, Iterable):
        value = [value]
    items: list[str] = []
    seen: set[str] = set()
    for raw in value:
        text = _clean_text(raw)
        if not text:
            continue
        text = text[:1].upper() + text[1:]
        if text.lower() not in seen:
            seen.add(text.lower())
            items.append(text)
    return items


@dataclass(frozen=True)
class DiseaseInfo:
    label: str
    display_name: str
    description: str | None
    medications: list[str] = field(default_factory=list)
    diets: list[str] = field(default_factory=list)
    precautions: list[str] = field(default_factory=list)
    workouts: list[str] = field(default_factory=list)

    @property
    def missing_sections(self) -> list[str]:
        missing = [] if self.description else ["description"]
        return missing + [name for name in LIST_SECTIONS if not getattr(self, name)]

    @property
    def is_complete(self) -> bool:
        return not self.missing_sections

    def section(self, name: str) -> Any:
        return getattr(self, name)


class KnowledgeService:
    def __init__(self, knowledge_base: dict[str, dict[str, Any]] | None, class_labels: Iterable[str]) -> None:
        self._raw = knowledge_base or {}
        self.class_labels = list(class_labels)
        self._cache: dict[str, DiseaseInfo] = {}

    @staticmethod
    def display_name(label: str) -> str:
        return display_name(label)

    def get(self, label: str) -> DiseaseInfo:
        if label not in self._cache:
            record = self._raw.get(label)
            if not isinstance(record, dict):
                record = {}
            self._cache[label] = DiseaseInfo(
                label=label,
                display_name=display_name(label),
                description=_clean_text(record.get("description")),
                medications=_clean_items(record.get("medications")),
                diets=_clean_items(record.get("diets")),
                precautions=_clean_items(record.get("precautions")),
                workouts=_clean_items(record.get("workouts")),
            )
        return self._cache[label]

    def coverage(self) -> dict[str, Any]:
        records = [self.get(label) for label in self.class_labels]
        incomplete = [
            {"label": r.label, "display_name": r.display_name, "missing": r.missing_sections}
            for r in records
            if not r.is_complete
        ]
        return {
            "total": len(records),
            "complete": len(records) - len(incomplete),
            "incomplete": incomplete,
        }

    def disease_names(self) -> list[str]:
        return sorted((display_name(label) for label in self.class_labels), key=str.lower)
