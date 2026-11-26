"""Facade for the optional AI features, registered as ``app.extensions["medrec_ai"]``.

It owns the API gateway and the server-side state store, enforces the per-session request
budget, prevents duplicate concurrent calls, caches answers for identical inputs (so ordinary
page reloads do not trigger new API calls) and falls back to local output whenever the API
cannot be used.
"""
from __future__ import annotations

import hashlib
import logging
from contextlib import contextmanager
from typing import Any, Iterator, Mapping

from .ai_chat_service import AIChatService
from .ai_safety_service import triage
from .ai_explanation_service import (
    AIExplanationService, facts_hash, local_coverage_explanation, local_result_explanation, record_facts,
)
from .ai_state import AIState, AIStateStore
from .ai_symptom_service import AISymptomService, SymptomProposal
from .openai_service import AIUnavailable, OpenAIGateway
from .symptom_parser import ParseResult

logger = logging.getLogger(__name__)

AI_LABEL = "AI-assisted explanation of the existing model result"
LOCAL_LABEL = "Local summary built from the model's exact evidence"


def result_fingerprint(interpretation) -> str:
    raw = "|".join([",".join(interpretation.recognized), ",".join(interpretation.negated),
                    ",".join(interpretation.unrecognized), str(int(interpretation.created_at))])
    return hashlib.sha256(raw.encode()).hexdigest()[:24]


class AIAssistant:
    def __init__(self, config: Mapping[str, Any], services, gateway: OpenAIGateway | None = None) -> None:
        self.services = services
        self.gateway = gateway or OpenAIGateway(config)
        self.store = AIStateStore(config.get("AI_STATE_TTL_SECONDS", 1800), config.get("AI_MAX_SESSIONS", 500))
        self.max_requests = int(config.get("OPENAI_MAX_REQUESTS_PER_SESSION", 30))
        self.simplify_enabled = bool(config.get("AI_SIMPLIFY_DATASET"))
        self.knowledge_reviewed = bool(config.get("AI_KNOWLEDGE_REVIEWED"))
        self.symptoms = (
            AISymptomService(self.gateway, services.vocabulary, int(config.get("AI_MAX_CLARIFICATIONS", 3)), services.parser)
            if services.vocabulary is not None else None
        )
        self.explainer = AIExplanationService(self.gateway)
        self.chat = AIChatService(self.gateway, int(config.get("AI_MAX_CHAT_TURNS", 8)),
                                  int(config.get("AI_MAX_CHAT_MESSAGE_LENGTH", 500)))

    # -- availability and state ---------------------------------------------------------------
    @property
    def available(self) -> bool:
        return self.gateway.configured and self.services.model_ready and self.symptoms is not None

    @property
    def model_name(self) -> str:
        return self.gateway.model

    def state(self, sid: Any) -> AIState | None:
        return self.store.get(sid)

    def create_state(self) -> AIState:
        return self.store.create()

    def discard(self, sid: Any) -> None:
        self.store.discard(sid)

    @contextmanager
    def request(self, state: AIState, purpose: str) -> Iterator[None]:
        """Budget and duplicate-call guard around one API call (the lock is not held during it)."""
        with state.lock:
            if purpose in state.in_flight:
                raise AIUnavailable("busy")
            if state.requests >= self.max_requests:
                raise AIUnavailable("budget")
            state.requests += 1
            state.in_flight.add(purpose)
        try:
            yield
        finally:
            with state.lock:
                state.in_flight.discard(purpose)

    # -- features ------------------------------------------------------------------------------
    def propose_symptoms(self, state: AIState, text: str, local: ParseResult, selected: list[str]) -> SymptomProposal:
        with self.request(state, "symptoms"):
            return self.symptoms.propose(text, local, selected)

    def _cached(self, state: AIState, key: str, refresh: bool, produce, fallback, label: str) -> dict[str, Any]:
        if not refresh:
            with state.lock:
                if key in state.cache:
                    return {**state.cache[key], "cached": True}
        try:
            with self.request(state, key.split(":", 1)[0]):
                sections = produce()
        except AIUnavailable as exc:
            return {"sections": fallback(), "source": "local", "label": LOCAL_LABEL, "notice": str(exc), "cached": False}
        except Exception as exc:  # noqa: BLE001 - an unexpected bug must still leave a usable page
            logger.error("AI explanation failed unexpectedly (%s); local summary shown", type(exc).__name__)
            return {"sections": fallback(), "source": "local", "label": LOCAL_LABEL,
                    "notice": str(AIUnavailable("unavailable")), "cached": False}
        result = {"sections": sections, "source": "ai", "label": label, "model": self.model_name, "notice": ""}
        with state.lock:
            state.cache[key] = result
        return {**result, "cached": False}

    def explain_result(self, state: AIState, facts: dict[str, Any], refresh: bool = False) -> dict[str, Any]:
        return self._cached(state, f"explanation:{facts_hash(facts)}", refresh,
                            lambda: self.explainer.explain_result(facts),
                            lambda: local_result_explanation(facts), AI_LABEL)

    def explain_coverage(self, state: AIState, facts: dict[str, Any], refresh: bool = False) -> dict[str, Any]:
        return self._cached(state, f"coverage:{facts_hash(facts)}", refresh,
                            lambda: self.explainer.explain_coverage(facts),
                            lambda: local_coverage_explanation(facts),
                            "AI-assisted guidance about this coverage limitation")

    def simplify_record(self, state: AIState, disease) -> dict[str, Any]:
        facts = record_facts(disease, self.knowledge_reviewed)
        key = f"simplify:{facts_hash(facts)}"
        with state.lock:
            if key in state.cache:
                return {**state.cache[key], "cached": True}
        with self.request(state, "simplify"):
            simplified = self.explainer.simplify_record(facts)
        result = {"simplified": simplified, "source": "ai", "model": self.model_name,
                  "missing": [name for name, value in (("description", facts["description"]), ("diet", facts["diet"]),
                                                       ("precautions", facts["precautions"]), ("lifestyle", facts["lifestyle"])) if not value],
                  "review_status": facts["source_review_status"]}
        with state.lock:
            state.cache[key] = result
        return {**result, "cached": False}

    def chat_reply(self, state: AIState, context: dict[str, Any], message: str) -> dict[str, Any]:
        if triage(message):  # answered locally: no API call, no budget used
            with state.lock:
                return self.chat.reply(state, context, message)
        with self.request(state, "chat"):
            return self.chat.reply(state, context, message)
