"""Test doubles for the optional AI layer. No test in the normal suite talks to the network."""
from __future__ import annotations

from typing import Any, Callable

from pydantic import BaseModel, ValidationError

from services.openai_service import AIUnavailable


class FakeGateway:
    """Drop-in replacement for OpenAIGateway.

    ``responses`` maps a purpose ("symptoms", "explanation", "coverage", "chat", "simplify") to a
    schema instance, a dict, an exception, or a callable receiving the payload. Every call is
    recorded so tests can assert exactly what would have been sent.
    """

    def __init__(self, model: str = "fake-model") -> None:
        self.model = model
        self.enabled = True
        self.configured = True
        self.calls: list[dict[str, Any]] = []
        self.responses: dict[str, Any] = {}
        self.listeners: list[Callable] = []

    def purposes(self) -> list[str]:
        return [call["purpose"] for call in self.calls]

    def structured(self, schema: type[BaseModel], *, instructions: str, payload: dict, purpose: str,
                   max_output_tokens: int | None = None) -> BaseModel:
        self.calls.append({"purpose": purpose, "payload": payload, "instructions": instructions, "schema": schema})
        handler = self.responses.get(purpose)
        if handler is None:
            raise AIUnavailable("unavailable")
        value = handler(payload) if callable(handler) else handler
        if isinstance(value, BaseException):
            raise value
        try:
            return value if isinstance(value, schema) else schema.model_validate(value)
        except ValidationError:  # same contract as the real gateway
            raise AIUnavailable("invalid_response") from None


def extraction(symptoms=(), ambiguous=(), unsupported=(), injection=False, language="English", note="Matched your words."):
    """Build a SymptomExtraction-shaped dict. symptoms: (phrase, key, status, certainty) tuples."""
    return {
        "symptoms": [{"phrase": p, "key": k, "status": s, "certainty": c} for p, k, s, c in symptoms],
        "ambiguous": [{"phrase": p, "options": list(o), "question": q} for p, o, q in ambiguous],
        "unsupported": list(unsupported),
        "contains_instructions": injection,
        "language": language,
        "note": note,
    }


EXPLANATION = {
    "in_short": "The model ranked Malaria first with 90.1% and Typhoid second with 9.5%.",
    "what_the_percentage_means": "It is the model's share of probability, not the chance that you have Malaria.",
    "reported_symptoms": "Your reported symptoms were common to both conditions.",
    "unreported_symptoms": "Typhoid usually also involves fatigue, which was not reported.",
    "why_not_the_alternative": "Missing Typhoid symptoms counted against Typhoid.",
    "what_the_model_does_not_know": "It does not use age, history or tests.",
}

COVERAGE = {
    "why_no_reliable_match": "The model could not match enough of your description.",
    "about_your_words": "Some words are outside the supported symptom list.",
    "what_you_can_do": "Try other words or use the symptom list.",
    "when_to_get_help": "Get urgent help for severe or sudden symptoms.",
}
