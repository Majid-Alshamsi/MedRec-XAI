"""The analysis pipeline: interpret input -> validate -> predict -> explain -> look up dataset info.

Input is parsed locally, validated against the official vocabulary and merged with
any symptoms picked in the browser.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

from .explanation_service import Explanation, ExplanationService
from .knowledge_service import DiseaseInfo, KnowledgeService
from .ml_service import Prediction, PredictionService
from .symptom_parser import SymptomParser, SymptomVocabulary

logger = logging.getLogger(__name__)

MAX_STORED_TERMS = 12
SESSION_VERSION = 2

INPUT_METHOD_LABELS = {
    "free_text": "Local parser",
    "list": "Local parser (symptom list)",
    "selection": "Symptom browser selection",
    "ai_assisted": "AI-assisted, confirmed by you",
}
SOURCE_CODES = {"s": "selected", "t": "text", "a": "ai"}


@dataclass
class Interpretation:
    recognized: list[str] = field(default_factory=list)
    sources: dict[str, list[str]] = field(default_factory=dict)  # key -> ["selected" | "text" | "ai"]
    unrecognized: list[str] = field(default_factory=list)
    negated: list[str] = field(default_factory=list)
    input_kind: str = "selection"  # "free_text" | "list" | "selection" | "ai_assisted"
    created_at: float = field(default_factory=time.time)

    @property
    def has_symptoms(self) -> bool:
        return bool(self.recognized)

    @property
    def method_label(self) -> str:
        return INPUT_METHOD_LABELS.get(self.input_kind, "Local parser")

    def to_session(self) -> dict[str, Any]:
        """Compact copy for the (signed, non-persistent) session cookie.

        The full input text is never stored - only symptom keys and the short unmapped fragments
        that the result page shows back to the user.
        """
        return {
            "v": SESSION_VERSION,
            "s": self.recognized,
            "src": {k: "".join(sorted({src[0] for src in v})) for k, v in self.sources.items()},
            "u": self.unrecognized[:MAX_STORED_TERMS],
            "n": self.negated[:MAX_STORED_TERMS],
            "k": self.input_kind,
            "t": int(self.created_at),
        }

    @classmethod
    def from_session(cls, data: Any, vocabulary: SymptomVocabulary) -> "Interpretation | None":
        if not isinstance(data, dict) or data.get("v") != SESSION_VERSION:
            return None
        keys, _ = vocabulary.validate_keys(data.get("s") or [])
        if not keys:
            return None
        names = SOURCE_CODES
        raw_sources = data.get("src") if isinstance(data.get("src"), dict) else {}
        sources = {k: [names[c] for c in str(raw_sources.get(k, "")) if c in names] for k in keys}

        def strings(name: str) -> list[str]:
            values = data.get(name) or []
            return [str(v)[:80] for v in values if isinstance(v, str)][:MAX_STORED_TERMS] if isinstance(values, list) else []

        negated, _ = vocabulary.validate_keys(strings("n"))
        return cls(
            recognized=keys,
            sources=sources,
            unrecognized=strings("u"),
            negated=negated,
            input_kind=str(data.get("k", "selection")),
            created_at=float(data.get("t") or 0),
        )


@dataclass(frozen=True)
class EvaluatedResult:
    prediction: Prediction
    explanation: Explanation | None
    disease: DiseaseInfo
    symptom_labels: tuple[str, ...]


class AnalysisService:
    def __init__(
        self,
        vocabulary: SymptomVocabulary,
        parser: SymptomParser,
        predictor: PredictionService,
        explainer: ExplanationService,
        knowledge: KnowledgeService,
        max_selected: int = 40,
    ) -> None:
        self.vocabulary = vocabulary
        self.parser = parser
        self.predictor = predictor
        self.explainer = explainer
        self.knowledge = knowledge
        self.max_selected = max_selected

    def interpret(self, text: str, selected: list[str] | None = None) -> Interpretation:
        text = text or ""
        selected_keys, invalid = self.vocabulary.validate_keys((selected or [])[: self.max_selected])
        if invalid:
            logger.info("Ignored %d invalid symptom selections", len(invalid))

        local = self.parser.parse(text)
        result = Interpretation(
            unrecognized=list(local.unrecognized),
            input_kind="free_text" if local.is_free_text else ("list" if text.strip() else "selection"),
        )
        sources: dict[str, list[str]] = {}

        def add(key: str, source: str) -> None:
            sources.setdefault(key, [])
            if source not in sources[key]:
                sources[key].append(source)

        for key in selected_keys:
            add(key, "selected")
        for key in local.recognized:
            add(key, "text")

        result.recognized = list(sources)
        result.sources = sources
        result.negated = [k for k in local.negated if k not in sources]
        return result

    def suggestions_for(self, terms: list[str], limit_terms: int = 6) -> dict[str, list[dict[str, str]]]:
        suggestions: dict[str, list[dict[str, str]]] = {}
        for term in terms[:limit_terms]:
            keys = self.parser.suggest(term)
            if keys:
                suggestions[term] = [{"key": k, "label": self.vocabulary.label(k)} for k in keys]
        return suggestions

    def evaluate(self, symptom_keys: list[str]) -> EvaluatedResult:
        prediction = self.predictor.predict(symptom_keys)
        explanation = self.explainer.explain(prediction)
        if explanation is not None and not explanation.is_consistent:
            logger.error("Explanation does not reproduce the model's log-odds; check the bundle")
        disease = self.knowledge.get(prediction.top.label)
        labels = tuple(self.vocabulary.label(k) for k in prediction.symptom_keys)
        return EvaluatedResult(prediction=prediction, explanation=explanation, disease=disease, symptom_labels=labels)

    def evaluate_indices(self, indices: list[int]) -> EvaluatedResult:
        return self.evaluate(self.vocabulary.keys_for_indices(indices))
