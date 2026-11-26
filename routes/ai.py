"""JSON endpoints for the optional AI features.

Every endpoint requires: AI configured on the server, the visitor's consent in this session, a
live server-side AI state and (where relevant) a current result. The result is always rebuilt
from the session on the server; the browser never supplies model output or context.
CSRF protection applies to every POST (the browser sends the token in the X-CSRFToken header).
"""
from __future__ import annotations

import time

from flask import Blueprint, current_app, flash, jsonify, redirect, request, session, url_for

from services.ai_chat_service import dataset_facts
from services.ai_explanation_service import coverage_facts, result_facts
from services.ai_safety_service import red_flags
from services.ai_service import result_fingerprint
from services.analysis_service import Interpretation
from services.openai_service import AIUnavailable

from .helpers import AI_CONSENT_KEY, AI_SID_KEY, assess_coverage, get_assistant, require_model

bp = Blueprint("ai", __name__, url_prefix="/api/assist")


class AIRequestError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


@bp.errorhandler(AIRequestError)
def _request_error(exc: AIRequestError):
    return jsonify(status="error", code=exc.status, message=exc.message), exc.status


def _state():
    assistant = get_assistant()
    if assistant is None:
        raise AIRequestError(404, "AI assistance is not available on this server.")
    if not session.get(AI_CONSENT_KEY):
        raise AIRequestError(403, "AI assistance is turned off. Turn it on to use this feature.")
    state = assistant.state(session.get(AI_SID_KEY))
    if state is None:
        raise AIRequestError(410, "Your AI session has expired. Turn AI assistance on again to continue.")
    return assistant, state


def _current_result():
    services = require_model()
    interpretation = Interpretation.from_session(session.get("analysis"), services.vocabulary)
    if interpretation is None or time.time() - interpretation.created_at > current_app.config["RESULT_TTL_SECONDS"]:
        raise AIRequestError(410, "This result has expired. Please run a new analysis.")
    evaluated = services.analysis.evaluate(interpretation.recognized)
    return services, interpretation, evaluated, assess_coverage(interpretation, evaluated)


def _bind(state, interpretation) -> None:
    key = result_fingerprint(interpretation)
    if state.result_key != key:
        state.reset_result(key)


def _json_body() -> dict:
    body = request.get_json(silent=True)
    if body is None:
        body = {}
    if not isinstance(body, dict):
        raise AIRequestError(400, "The request body must be a JSON object.")
    return body


def _result_coverage_facts(services, interpretation, evaluated, coverage):
    vocabulary = services.vocabulary
    return coverage_facts(
        situation="insufficient_evidence",
        reasons=coverage.reasons(),
        recognized=[vocabulary.label(k) for k in evaluated.prediction.symptom_keys],
        words=list(interpretation.unrecognized),
        negated=[vocabulary.label(k) for k in interpretation.negated],
        flags=[vocabulary.label(k) for k in red_flags(evaluated.prediction.symptom_keys)],
    )


@bp.post("/explain")
def explain():
    assistant, state = _state()
    body = _json_body()
    services, interpretation, evaluated, coverage = _current_result()
    _bind(state, interpretation)
    refresh = body.get("refresh") is True
    if not coverage.is_reliable_match:
        facts = _result_coverage_facts(services, interpretation, evaluated, coverage)
        return jsonify(assistant.explain_coverage(state, facts, refresh))
    facts = result_facts(interpretation, evaluated, coverage, services.vocabulary)
    return jsonify(assistant.explain_result(state, facts, refresh))


@bp.post("/coverage")
def coverage_guidance():
    assistant, state = _state()
    body = _json_body()
    if body.get("context") == "no_match":
        with state.lock:
            facts = state.no_match
        if not facts:
            raise AIRequestError(410, "This page has expired. Please describe your symptoms again.")
        return jsonify(assistant.explain_coverage(state, facts, body.get("refresh") is True))
    services, interpretation, evaluated, coverage = _current_result()
    _bind(state, interpretation)
    facts = _result_coverage_facts(services, interpretation, evaluated, coverage)
    return jsonify(assistant.explain_coverage(state, facts, body.get("refresh") is True))


@bp.post("/simplify")
def simplify():
    assistant, state = _state()
    _json_body()
    if not assistant.simplify_enabled:
        raise AIRequestError(404, "Simplified dataset wording is not enabled on this server.")
    _, interpretation, evaluated, coverage = _current_result()
    if not coverage.is_reliable_match:
        raise AIRequestError(409, "Dataset information is only shown for a reliable model match.")
    _bind(state, interpretation)
    try:
        return jsonify(assistant.simplify_record(state, evaluated.disease))
    except AIUnavailable as exc:
        raise AIRequestError(503, f"{exc} The original dataset information above is unchanged.") from None


@bp.post("/chat")
def chat():
    assistant, state = _state()
    body = _json_body()
    if set(body) - {"message"}:
        raise AIRequestError(400, "Unexpected fields in the request.")
    message = assistant.chat.normalize_message(body.get("message"))
    if message is None:
        limit = current_app.config["AI_MAX_CHAT_MESSAGE_LENGTH"]
        raise AIRequestError(400, f"Please type a question of up to {limit} characters.")
    services, interpretation, evaluated, coverage = _current_result()
    _bind(state, interpretation)
    max_turns = current_app.config["AI_MAX_CHAT_TURNS"]
    with state.lock:
        if state.chat_turns >= max_turns:
            raise AIRequestError(429, f"This conversation has reached its limit of {max_turns} questions. "
                                      "Clear it to start a new one.")
    context = result_facts(interpretation, evaluated, coverage, services.vocabulary)
    context["result_presentation"] = (
        "reliable model match" if coverage.is_reliable_match
        else "no reliable match: the closest-ranked condition must not be presented as the person's condition"
    )
    context["coverage_reasons"] = coverage.reasons()
    if coverage.is_reliable_match:
        context["dataset"] = dataset_facts(evaluated.disease, assistant.knowledge_reviewed)
    try:
        reply = assistant.chat_reply(state, context, message)
    except AIUnavailable as exc:
        raise AIRequestError(503, str(exc)) from None
    return jsonify(reply)


@bp.post("/chat/clear")
def chat_clear():
    _, state = _state()
    with state.lock:
        state.chat.clear()
        state.chat_turns = 0
    return jsonify(status="cleared", remaining=current_app.config["AI_MAX_CHAT_TURNS"])


def _back(default: str = "prediction.analyze"):
    target = {"result": "prediction.result", "analyze": "prediction.analyze"}.get(request.form.get("next", ""), default)
    return redirect(url_for(target), code=303)


@bp.post("/enable")
def enable():
    assistant = get_assistant()
    if assistant is None:
        flash("AI assistance is not available on this server.", "warning")
        return _back()
    session[AI_CONSENT_KEY] = True
    state = assistant.state(session.get(AI_SID_KEY))
    if state is None:
        state = assistant.create_state()
        session[AI_SID_KEY] = state.sid
    flash("AI assistance is on for this browser session. You can turn it off at any time.", "success")
    return _back()


@bp.post("/disable")
def disable():
    assistant = current_app.extensions.get("medrec_ai")
    if assistant is not None:
        assistant.discard(session.get(AI_SID_KEY))
    session.pop(AI_SID_KEY, None)
    session.pop(AI_CONSENT_KEY, None)
    flash("AI assistance is off. Nothing more will be sent to the external AI service.", "success")
    return _back()
