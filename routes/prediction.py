"""Symptom analysis flow: form -> interpretation -> result (Post/Redirect/Get via the session).

With optional AI assistance (server-enabled and consented), unclear free text may first be
shown on a review step where the visitor confirms or corrects the proposed symptoms and answers
at most a few clarification questions. Only confirmed, validated symptom keys reach the model.
"""
from __future__ import annotations

import hmac
import time

from flask import Blueprint, current_app, flash, redirect, render_template, request, session, url_for

from services.ai_explanation_service import coverage_facts, result_facts
from services.ai_chat_service import suggested_questions
from services.ai_safety_service import red_flags
from services.ai_service import result_fingerprint
from services.analysis_service import Interpretation
from services.openai_service import AIUnavailable

from .helpers import (
    AI_CONSENT_KEY, AI_SID_KEY, assess_coverage, current_ai_state, ensure_ai_state, get_assistant, model_info,
    require_model,
)

bp = Blueprint("prediction", __name__)

SESSION_KEY = "analysis"
REVIEW_TTL_SECONDS = 30 * 60
ORIGIN_SOURCES = {"selected": ["selected"], "local": ["text"], "both": ["text", "ai"], "ai": ["ai"]}


def _review_view(review: dict | None) -> dict | None:
    """Template view of a pending AI review: candidates plus only the current question."""
    if not review:
        return None
    questions = review["questions"]
    position = review["position"]
    return {
        **review,
        "current": questions[position] if position < len(questions) else None,
        "step": position + 1,
        "total": len(questions),
        "last": position >= len(questions) - 1,
    }


def _analyze_page(status: int = 200, *, error: str | None = None, text: str = "", selected: list[str] | None = None, review=None):
    services = require_model()
    selected = selected or []
    return (
        render_template(
            "analyze.html",
            catalog=services.vocabulary.catalog(),
            examples=services.examples,
            error=error,
            text=text,
            selected=selected,
            selected_labels={k: services.vocabulary.label(k) for k in selected},
            official_size=len(services.vocabulary),
            max_length=current_app.config["MAX_SYMPTOM_TEXT_LENGTH"],
            max_selected=current_app.config["MAX_SELECTED_SYMPTOMS"],
            review=_review_view(review),
        ),
        status,
    )


def _no_match_page(text: str, interpretation: Interpretation):
    services = require_model()
    config = current_app.config
    state = current_ai_state()
    if state is not None:
        # Context for the optional AI guidance panel (kept server-side, never in the cookie).
        with state.lock:
            state.no_match = coverage_facts(
                situation="no_symptoms_recognized", reasons=[], recognized=[],
                words=list(interpretation.unrecognized),
                negated=[services.vocabulary.label(k) for k in interpretation.negated], flags=[],
            )
    return (
        render_template(
            "no_match.html",
            text=text,
            interpretation=interpretation,
            suggestions=services.analysis.suggestions_for(interpretation.unrecognized),
            catalog=services.vocabulary.catalog(),
            official_size=len(services.vocabulary),
            examples=services.examples,
            max_length=config["MAX_SYMPTOM_TEXT_LENGTH"],
            max_selected=config["MAX_SELECTED_SYMPTOMS"],
            labels={k: services.vocabulary.label(k) for k in interpretation.negated},
        ),
        422,
    )


def _store_result(interpretation: Interpretation):
    session[SESSION_KEY] = interpretation.to_session()
    state = current_ai_state()
    if state is not None:
        state.reset_result(result_fingerprint(interpretation))
    return redirect(url_for("prediction.result"), code=303)


def _update_consent():
    """Record the visitor's AI choice from the analyze form. Returns their AI state or None."""
    assistant = get_assistant()
    if assistant is None:
        session.pop(AI_CONSENT_KEY, None)
        return None
    if request.form.get("ai_consent") != "yes":
        assistant.discard(session.pop(AI_SID_KEY, None))
        session.pop(AI_CONSENT_KEY, None)
        return None
    session[AI_CONSENT_KEY] = True
    state = assistant.state(session.get(AI_SID_KEY))
    if state is None:
        state = assistant.create_state()
        session[AI_SID_KEY] = state.sid
    return state


@bp.get("/analyze")
def analyze():
    services = require_model()
    selected: list[str] = []
    if request.args.get("refine"):
        stored = Interpretation.from_session(session.get(SESSION_KEY), services.vocabulary)
        if stored:
            selected = stored.recognized
    elif request.args.get("review") == "edit":
        # Leave a pending AI review for the manual symptom browser, keeping what was ticked.
        state = current_ai_state()
        if state is not None and state.review:
            with state.lock:
                review, state.review = state.review, None
            answered = [k for keys in review["answered"].values() for k in keys]
            selected = list(dict.fromkeys([c["key"] for c in review["candidates"] if c["checked"]] + answered))
            selected = selected[: current_app.config["MAX_SELECTED_SYMPTOMS"]]
    return _analyze_page(selected=selected)


@bp.post("/analyze")
def analyze_submit():
    services = require_model()
    config = current_app.config
    if request.form.get("action") in ("review", "review_finish"):
        return _submit_review()

    text = request.form.get("symptom_text", "")
    selected = [s for s in request.form.getlist("selected_symptoms") if isinstance(s, str)]

    if len(text) > config["MAX_SYMPTOM_TEXT_LENGTH"]:
        return _analyze_page(
            400,
            error=f"Please shorten your description to {config['MAX_SYMPTOM_TEXT_LENGTH']:,} characters or fewer.",
            text=text[: config["MAX_SYMPTOM_TEXT_LENGTH"]],
        )
    if len(selected) > config["MAX_SELECTED_SYMPTOMS"]:
        return _analyze_page(400, error=f"Please select at most {config['MAX_SELECTED_SYMPTOMS']} symptoms.", text=text)
    text = text.strip()
    if not text and not selected:
        return _analyze_page(400, error="Please describe at least one symptom, or choose one from the symptom list.")

    state = _update_consent()
    interpretation = services.analysis.interpret(text, selected)

    if state is not None:
        with state.lock:
            state.review = None
        assistant = get_assistant()
        local = services.parser.parse(text)
        if assistant.symptoms.should_interpret(text, local):
            valid_selected, _ = services.vocabulary.validate_keys(selected[: config["MAX_SELECTED_SYMPTOMS"]])
            try:
                proposal = assistant.propose_symptoms(state, text, local, valid_selected)
            except AIUnavailable as exc:
                flash(f"{exc} Your description was analyzed with the local parser.", "warning")
            else:
                if proposal.needs_review:
                    with state.lock:
                        state.review = proposal.to_state(valid_selected)
                        review = state.review
                    return _analyze_page(text=text, selected=valid_selected, review=review)
                # The AI agreed with the local parser: continue exactly as without AI.

    if not interpretation.has_symptoms:
        return _no_match_page(text, interpretation)
    return _store_result(interpretation)


def _submit_review():
    """Apply the visitor's confirmations and the answer to the current clarification question."""
    config = current_app.config
    text = request.form.get("symptom_text", "")[: config["MAX_SYMPTOM_TEXT_LENGTH"]].strip()
    state = current_ai_state()
    review = state.review if state is not None else None
    token = request.form.get("review_token", "")
    if (review is None or not hmac.compare_digest(str(review["token"]), str(token))
            or time.time() - review["created"] > REVIEW_TTL_SECONDS):
        return _analyze_page(400, error="This review has expired. Please submit your description again.", text=text)

    with state.lock:
        allowed = {c["key"] for c in review["candidates"]}
        chosen = request.form.getlist("confirmed_symptoms")
        if len(chosen) > config["MAX_SELECTED_SYMPTOMS"] or any(k not in allowed for k in chosen):
            return _analyze_page(400, error="That symptom confirmation was not valid. Please try again.", text=text)
        for candidate in review["candidates"]:
            candidate["checked"] = candidate["key"] in chosen

        questions = review["questions"]
        if review["position"] < len(questions):
            question = questions[review["position"]]
            options = {o["key"] for o in question["options"]}
            answers = list(dict.fromkeys(request.form.getlist("clarify")))
            if any(a not in options for a in answers):
                return _analyze_page(400, error="That answer was not one of the options. Please try again.", text=text)
            review["answered"][question["id"]] = answers
            review["position"] += 1  # each question is asked once: no loops

        if review["position"] < len(questions) and request.form.get("action") != "review_finish":
            return _analyze_page(text=text, selected=review["selected"], review=review)

        state.review = None
    return _finish_review(review, text)


def _finish_review(review: dict, text: str):
    services = require_model()
    keys: list[str] = []
    sources: dict[str, list[str]] = {}
    for candidate in review["candidates"]:
        if candidate["checked"]:
            keys.append(candidate["key"])
            sources[candidate["key"]] = ORIGIN_SOURCES.get(candidate["origin"], ["ai"])
    for answers in review["answered"].values():
        for key in answers:
            if key not in sources:
                keys.append(key)
                sources[key] = ["ai"]
    keys, _ = services.vocabulary.validate_keys(keys)
    keys = keys[: current_app.config["MAX_SELECTED_SYMPTOMS"]]
    unclear = [q["phrase"] for q in review["questions"] if not review["answered"].get(q["id"])]
    unrecognized = list(dict.fromkeys(review["unsupported"] + unclear))
    interpretation = Interpretation(
        recognized=keys,
        sources={k: sources.get(k, ["ai"]) for k in keys},
        negated=[n["key"] for n in review["negated"] if n["key"] not in keys],
        unrecognized=unrecognized,
        input_kind="ai_assisted",
    )
    if not interpretation.has_symptoms:
        return _no_match_page(text, interpretation)
    return _store_result(interpretation)


@bp.get("/result")
def result():
    services = require_model()
    interpretation = Interpretation.from_session(session.get(SESSION_KEY), services.vocabulary)
    if interpretation is None:
        flash("Describe your symptoms to generate a result.", "info")
        return redirect(url_for("prediction.analyze"))
    if time.time() - interpretation.created_at > current_app.config["RESULT_TTL_SECONDS"]:
        session.pop(SESSION_KEY, None)
        flash("Your previous result expired. Please run the analysis again.", "info")
        return redirect(url_for("prediction.analyze"))

    evaluated = services.analysis.evaluate(interpretation.recognized)
    vocabulary = services.vocabulary
    coverage = assess_coverage(interpretation, evaluated)
    questions = []
    state = ensure_ai_state()
    if state is not None:
        key = result_fingerprint(interpretation)
        if state.result_key != key:
            state.reset_result(key)
        questions = suggested_questions(result_facts(interpretation, evaluated, coverage, vocabulary),
                                        insufficient=not coverage.is_reliable_match)
    return render_template(
        "result.html",
        result=evaluated,
        prediction=evaluated.prediction,
        explanation=evaluated.explanation,
        disease=evaluated.disease,
        interpretation=interpretation,
        coverage=coverage,
        red_flag_labels=[vocabulary.label(k) for k in red_flags(evaluated.prediction.symptom_keys)],
        chat_questions=questions,
        symptoms=[
            {"key": k, "label": vocabulary.label(k), "sources": interpretation.sources.get(k, [])}
            for k in evaluated.prediction.symptom_keys
        ],
        negated_labels=[vocabulary.label(k) for k in interpretation.negated],
        suggestions=services.analysis.suggestions_for(interpretation.unrecognized),
        info=model_info(services),
    )


@bp.post("/result/clear")
def clear_result():
    state = current_ai_state()
    if state is not None:
        state.reset_result(None)
    session.pop(SESSION_KEY, None)
    flash("The result was cleared from this browser session.", "success")
    return redirect(url_for("prediction.analyze"), code=303)
