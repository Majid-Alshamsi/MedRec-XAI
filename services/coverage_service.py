"""Confidence and coverage policy for presenting a model result.

The policy only decides *how a result is presented*. It never changes the model's probabilities,
ranking or explanation. Thresholds are configurable and have not been clinically calibrated.

Categories
* ``supported`` - the top probability reaches ``confidence_threshold`` (default 0.95).
* ``low_confidence`` - a model result below that threshold. It is still the trained model's output,
  but it is presented as one possibility among the listed alternatives, never as a conclusion.
* ``insufficient`` - the model cannot reliably assess the input: its best match received less than
  ``abstention_threshold`` (default 0.50) of the probability, or most of what was described could
  not be represented by the supported symptom vocabulary. No single condition is presented as a
  match. (Input with no recognized symptoms never reaches the model at all.)

A low score does not prove that the cause lies outside the 41 supported conditions, and a high
score does not rule that out: the model can only rank the conditions it was trained on.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

SUPPORTED = "supported"
LOW_CONFIDENCE = "low_confidence"
INSUFFICIENT = "insufficient"


@dataclass(frozen=True)
class CoverageAssessment:
    status: str
    reason_codes: tuple[str, ...]
    top_probability: float
    confidence_threshold: float
    abstention_threshold: float
    recognized_count: int
    unmapped_terms: tuple[str, ...]

    @property
    def is_reliable_match(self) -> bool:
        return self.status != INSUFFICIENT

    @property
    def category(self) -> str:
        """"A" = presented as the model's ranking, "B" = outside coverage / insufficient evidence."""
        return "B" if self.status == INSUFFICIENT else "A"

    @property
    def below_threshold(self) -> bool:
        return self.top_probability < self.confidence_threshold

    def reasons(self) -> list[str]:
        text = {
            "low_evidence": (
                f"The model's closest match received only {self.top_probability * 100:.1f}% of its "
                f"probability, below the {self.abstention_threshold * 100:.0f}% minimum this application "
                "uses before naming a single supported condition."
            ),
            "unmapped_input": (
                f"Most of what you described ({len(self.unmapped_terms)} of "
                f"{len(self.unmapped_terms) + self.recognized_count} items) could not be represented by "
                "the model's supported symptoms, so the model only saw part of your description."
            ),
        }
        return [text[code] for code in self.reason_codes if code in text]


class CoveragePolicy:
    def __init__(self, confidence_threshold: float = 0.95, abstention_threshold: float = 0.50) -> None:
        self.confidence_threshold = float(confidence_threshold)
        self.abstention_threshold = min(float(abstention_threshold), self.confidence_threshold)

    def assess(self, top_probability: float, recognized_count: int, unmapped_terms: Sequence[str] = ()) -> CoverageAssessment:
        unmapped = tuple(t for t in unmapped_terms if t)
        codes = []
        if top_probability < self.abstention_threshold:
            codes.append("low_evidence")
        if unmapped and len(unmapped) >= max(1, recognized_count):
            codes.append("unmapped_input")
        if codes:
            status = INSUFFICIENT
        elif top_probability < self.confidence_threshold:
            status = LOW_CONFIDENCE
        else:
            status = SUPPORTED
        return CoverageAssessment(
            status=status,
            reason_codes=tuple(codes),
            top_probability=float(top_probability),
            confidence_threshold=self.confidence_threshold,
            abstention_threshold=self.abstention_threshold,
            recognized_count=int(recognized_count),
            unmapped_terms=unmapped,
        )
