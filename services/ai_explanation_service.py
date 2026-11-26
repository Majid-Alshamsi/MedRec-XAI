"""Plain-language explanations of an existing result, and simplified dataset wording.

The facts handed to the language model are built only from the deployed model's own output
(probabilities, ranking) and the exact Bernoulli Naive Bayes explanation. Every answer is checked
before display; if it fails a check, or the API is unavailable, a deterministic local explanation
built from the same facts is shown instead. The original technical explanation is never replaced.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from pydantic import BaseModel, ConfigDict

from .ai_safety_service import (
    BASE_POLICY, MODEL_SCOPE, claims_personal_probability, clean_text, contains_dose, unsupported_percentages,
)
from .coverage_service import CoverageAssessment
from .explanation_service import MEANINGFUL_CONTRIBUTION
from .knowledge_service import DiseaseInfo
from .result_context import format_confidence

FIELD_LIMIT = 700
STATUS_WORDS = {
    "supported": "high model confidence (at or above the threshold)",
    "low_confidence": "lower model confidence (below the threshold): one possibility among the alternatives",
    "insufficient": "insufficient evidence: no condition is presented as a match",
}
MODEL_LIMITS_TEXT = (
    "The model only knows 41 conditions and 131 symptoms. It does not use your age, sex, medical "
    "history, how long or how badly you have had symptoms, test results, vital signs or medicines, "
    "and it cannot recognise conditions outside its list. It always ranks its 41 conditions, even "
    "when the real cause is something else."
)
NOT_A_DIAGNOSIS = (
    "This is a model ranking for learning purposes, not a diagnosis. Please talk to a qualified "
    "health professional about any health concern."
)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ResultExplanation(_Strict):
    in_short: str
    what_the_percentage_means: str
    reported_symptoms: str
    unreported_symptoms: str
    why_not_the_alternative: str
    what_the_model_does_not_know: str


class CoverageExplanation(_Strict):
    why_no_reliable_match: str
    about_your_words: str
    what_you_can_do: str
    when_to_get_help: str


class TermDefinition(_Strict):
    term: str
    meaning: str


class SimplifiedRecord(_Strict):
    overview: str
    diet: list[str]
    precautions: list[str]
    lifestyle: list[str]
    terms: list[TermDefinition]


EXPLAIN_TASK = """Task: explain the existing MedRec model result in "facts" to a non-expert, in plain English.
Fill every field with 1-3 short sentences:
- in_short: which condition the model ranked first and its percentage, and the runner-up.
- what_the_percentage_means: what the model's percentage is and is not (not the chance of having the disease); mention the confidence policy status.
- reported_symptoms: which reported symptoms pushed the comparison towards which condition, using reported_symptom_evidence only.
- unreported_symptoms: how symptoms that were NOT reported affected the comparison, using unreported_symptom_evidence only.
- why_not_the_alternative: why the runner-up ranked lower, based on comparison facts only.
- what_the_model_does_not_know: what information the model does not consider.
Only use the facts. Never add medical causes, tests, treatments or advice."""

COVERAGE_TASK = """Task: the MedRec model could not reliably match this person's description (see "facts").
Write plain, kind text in each field (1-3 short sentences):
- why_no_reliable_match: explain the coverage limitation using facts.situation and facts.reasons. Do not guess what condition the person has.
- about_your_words: explain that the listed words could not be matched to the model's supported symptoms; you may say that some may be described differently in the symptom list. Never claim they match a specific condition.
- what_you_can_do: suggest describing symptoms in other words, choosing from the official symptom list, or asking a health professional.
- when_to_get_help: general warning signs that need urgent care (such as severe or sudden pain, trouble breathing, fainting, confusion, heavy bleeding) and advice to seek professional care if worried. Mention red_flag_symptoms if any are listed.
Never name a possible diagnosis and never give percentages."""

SIMPLIFY_TASK = """Task: rewrite the project dataset record in "record" in plain, everyday English for a non-expert.
- overview: the description in 1-3 short sentences; empty string if the description is missing.
- diet, precautions, lifestyle: one simplified line per original item, in the same order; never add, merge, remove or reorder items; empty list if the original list is empty.
- terms: up to 5 difficult words that appear in the record, each with a short everyday meaning.
Keep the original meaning exactly, including anything questionable; do not correct, extend or add advice, numbers, doses, durations or new instructions."""


def _pct(probability: float) -> str:
    return format_confidence(probability)


def facts_hash(facts: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(facts, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:32]


def result_facts(interpretation, evaluated, coverage: CoverageAssessment, vocabulary) -> dict[str, Any]:
    """The only description of a result that ever leaves the server (no free text from the user)."""
    prediction = evaluated.prediction
    ranking = list(prediction.ranking[:5])
    shown = sum(s.probability for s in ranking[:4])
    facts: dict[str, Any] = {
        "ranking_top5": [{"rank": s.rank, "condition": s.display_name, "model_probability": _pct(s.probability)} for s in ranking],
        "share_of_all_other_conditions": _pct(max(1.0 - shown, 0.0)),
        "confidence_policy": {
            "status": STATUS_WORDS.get(coverage.status, coverage.status),
            "high_confidence_threshold": f"{coverage.confidence_threshold * 100:.0f}%",
            "minimum_for_naming_a_match": f"{coverage.abstention_threshold * 100:.0f}%",
            "top_result_below_threshold": coverage.below_threshold,
            "note": "Thresholds are application settings and have not been clinically calibrated.",
        },
        "reported_symptoms": [vocabulary.label(k) for k in prediction.symptom_keys],
        "symptoms_the_user_said_they_do_not_have": [vocabulary.label(k) for k in interpretation.negated],
        "words_that_could_not_be_used": list(interpretation.unrecognized),
        "model_scope": MODEL_SCOPE,
    }
    e = evaluated.explanation
    if e is not None:
        pred, alt = e.predicted.display_name, e.runner_up.display_name

        def evidence(c) -> dict[str, Any]:
            if abs(c.contribution) < MEANINGFUL_CONTRIBUTION:
                effect = "little difference"
            else:
                effect = f"favours {pred}" if c.contribution > 0 else f"favours {alt}"
            return {
                "symptom": c.label,
                "effect": effect,
                "strength": c.strength,
                "share_of_predicted_condition_training_records_with_it": f"{c.p_predicted * 100:.0f}%",
                "share_of_runner_up_training_records_with_it": f"{c.p_runner_up * 100:.0f}%",
            }

        facts["comparison"] = {
            "predicted": pred,
            "runner_up": alt,
            "model_preference": f"{pred} is rated about {e.odds_text} times as likely as {alt}",
            "exact_explanation_summary": e.summary,
            "reported_symptom_evidence": [evidence(c) for c in e.reported],
            "unreported_symptom_evidence": [evidence(c) for c in e.unreported],
            "evidence_totals_log_odds": {
                "reported_symptoms": round(e.reported_total, 2),
                "unreported_symptoms": round(e.unreported_total, 2),
                "base_rates_and_engineered_features": round(e.prior_difference + e.engineered_total, 2),
                "meaning": f"positive values favour {pred}, negative values favour {alt}",
            },
        }
    return facts


def allowed_percentages(facts: Any) -> list[float]:
    """Every percentage that appears in the facts (what an answer may quote)."""
    text = json.dumps(facts, ensure_ascii=False)
    values = [float(v) for v in re.findall(r"(\d{1,3}(?:\.\d+)?)%", text)]
    if "<0.1%" in text:
        values.append(0.05)
    return values


def _join(items: list[str]) -> str:
    items = [i for i in items if i]
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def local_result_explanation(facts: dict[str, Any]) -> list[dict[str, str]]:
    """Deterministic plain-language explanation from the same facts (used when AI is unavailable)."""
    top = facts["ranking_top5"][0]
    second = facts["ranking_top5"][1] if len(facts["ranking_top5"]) > 1 else None
    policy = facts["confidence_policy"]
    in_short = f"The model ranked {top['condition']} first, with {top['model_probability']} of its probability."
    if second:
        in_short += f" {second['condition']} came second with {second['model_probability']}."
    if policy["top_result_below_threshold"]:
        in_short += (f" That is below the {policy['high_confidence_threshold']} level this application uses for a "
                     "high-confidence result, so treat it as one possibility among the alternatives.")
    sections = [
        {"key": "in_short", "title": "In short", "text": in_short},
        {"key": "percentage", "title": "What the percentage means", "text": (
            f"{top['model_probability']} is how the model shared out its probability across the 41 conditions "
            f"it knows, using only the symptoms it received. It is not the chance that you have {top['condition']}, "
            "and the model's numbers have not been clinically calibrated.")},
    ]
    comparison = facts.get("comparison")
    if comparison:
        pred, alt = comparison["predicted"], comparison["runner_up"]
        towards_pred = [e["symptom"].lower() for e in comparison["reported_symptom_evidence"] if e["effect"] == f"favours {pred}"]
        towards_alt = [e["symptom"].lower() for e in comparison["reported_symptom_evidence"] if e["effect"] == f"favours {alt}"]
        if towards_pred and towards_alt:
            reported = f"Of the symptoms you reported, {_join(towards_pred)} pointed towards {pred}, while {_join(towards_alt)} pointed more towards {alt}."
        elif towards_pred:
            reported = f"The symptoms you reported, especially {_join(towards_pred[:3])}, pointed towards {pred} rather than {alt}."
        elif towards_alt:
            reported = f"On their own, the symptoms you reported ({_join(towards_alt[:3])}) pointed slightly more towards {alt}. The decision came from other evidence."
        else:
            reported = f"The symptoms you reported are about equally common in {pred} and {alt}, so they did not separate the two."
        absent_alt = [e["symptom"].lower() for e in comparison["unreported_symptom_evidence"] if e["effect"] == f"favours {pred}"]
        absent_pred = [e["symptom"].lower() for e in comparison["unreported_symptom_evidence"] if e["effect"] == f"favours {alt}"]
        parts = []
        if absent_alt:
            parts.append(f"{alt} usually also involves {_join(absent_alt[:3])}, which you did not report, and that counted against {alt}")
        if absent_pred:
            parts.append(f"{_join(absent_pred[:3])} is typical of {pred} and was not reported, which counted slightly against {pred}")
        unreported = ("The model also counts symptoms you did not mention as absent. " + "; ".join(parts) + ".") if parts else (
            "Symptoms you did not mention made little difference to this comparison.")
        sections += [
            {"key": "reported", "title": "Symptoms you reported", "text": reported},
            {"key": "unreported", "title": "Symptoms you did not report", "text": unreported},
            {"key": "alternative", "title": f"Why {alt} ranked lower", "text": comparison["exact_explanation_summary"]},
        ]
    sections.append({"key": "limits", "title": "What the model does not consider", "text": MODEL_LIMITS_TEXT})
    return sections


def local_coverage_explanation(facts: dict[str, Any]) -> list[dict[str, str]]:
    words = facts.get("words_not_recognized") or []
    flags = facts.get("red_flag_symptoms") or []
    if facts.get("situation") == "no_symptoms_recognized":
        why = "None of the words in your description matched the symptoms this model was trained on, so no prediction was made."
    else:
        why = " ".join(facts.get("reasons") or []) or "The model could not single out one supported condition from this input."
    why += " MedRec XAI only covers 41 conditions, so a missing or weak match does not tell you what the cause is."
    about = (f"These words could not be matched: {_join([f'“{w}”' for w in words[:6]])}. Some may be listed under a "
             "different name in the official symptom list; others are simply outside what this model covers.") if words else (
             "Everything that was recognized is shown on this page; nothing else was used.")
    help_text = ("Get urgent medical help for severe or sudden pain, trouble breathing, fainting, confusion, heavy bleeding "
                 "or symptoms that are quickly getting worse.")
    if flags:
        help_text = f"You mentioned {_join([f.lower() for f in flags])}, which can be serious. " + help_text
    return [
        {"key": "why", "title": "Why there is no reliable match", "text": why},
        {"key": "words", "title": "About your words", "text": about},
        {"key": "next", "title": "What you can do", "text": "Try describing your symptoms in other words, choose them from the official symptom list, or speak to a health professional."},
        {"key": "help", "title": "When to get help", "text": help_text + " If you are worried, contact a health professional."},
    ]


def coverage_facts(*, situation: str, reasons: list[str], recognized: list[str], words: list[str], negated: list[str], flags: list[str]) -> dict[str, Any]:
    return {
        "situation": situation,
        "reasons": reasons,
        "recognized_symptoms": recognized,
        "words_not_recognized": words,
        "symptoms_the_user_said_they_do_not_have": negated,
        "red_flag_symptoms": flags,
        "model_scope": MODEL_SCOPE,
    }


def record_facts(disease: DiseaseInfo, reviewed: bool) -> dict[str, Any]:
    """Dataset content that may be simplified. Medication entries are deliberately excluded."""
    return {
        "condition": disease.display_name,
        "description": disease.description or "",
        "diet": list(disease.diets),
        "precautions": list(disease.precautions),
        "lifestyle": list(disease.workouts),
        "source_review_status": "reviewed by the project team" if reviewed else "not clinically reviewed",
    }


def _source_numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:\.\d+)?", text))


class AIExplanationService:
    def __init__(self, gateway) -> None:
        self.gateway = gateway

    def _checked(self, texts: list[str], facts: Any) -> bool:
        """Reject invented percentages, dose-like text and claims about the person's own chances."""
        allowed = allowed_percentages(facts)
        return all(
            not unsupported_percentages(t, allowed) and not contains_dose(t) and not claims_personal_probability(t)
            for t in texts
        )

    def explain_result(self, facts: dict[str, Any]) -> list[dict[str, str]]:
        """AI explanation sections. Raises AIUnavailable (the caller falls back to the local text)."""
        from .openai_service import AIUnavailable

        output = self.gateway.structured(ResultExplanation, instructions=f"{BASE_POLICY}\n\n{EXPLAIN_TASK}",
                                         payload={"facts": facts}, purpose="explanation", max_output_tokens=900)
        comparison = facts.get("comparison") or {}
        alt = comparison.get("runner_up") or (facts["ranking_top5"][1]["condition"] if len(facts["ranking_top5"]) > 1 else "the runner-up")
        sections = [
            {"key": "in_short", "title": "In short", "text": output.in_short},
            {"key": "percentage", "title": "What the percentage means", "text": output.what_the_percentage_means},
            {"key": "reported", "title": "Symptoms you reported", "text": output.reported_symptoms},
            {"key": "unreported", "title": "Symptoms you did not report", "text": output.unreported_symptoms},
            {"key": "alternative", "title": f"Why {alt} ranked lower", "text": output.why_not_the_alternative},
            {"key": "limits", "title": "What the model does not consider", "text": output.what_the_model_does_not_know},
        ]
        for section in sections:
            section["text"] = clean_text(section["text"], FIELD_LIMIT)
        sections = [s for s in sections if s["text"]]
        if len(sections) < 4 or not self._checked([s["text"] for s in sections], facts):
            raise AIUnavailable("invalid_response")
        return sections

    def explain_coverage(self, facts: dict[str, Any]) -> list[dict[str, str]]:
        from .openai_service import AIUnavailable

        output = self.gateway.structured(CoverageExplanation, instructions=f"{BASE_POLICY}\n\n{COVERAGE_TASK}",
                                         payload={"facts": facts}, purpose="coverage", max_output_tokens=700)
        sections = [
            {"key": "why", "title": "Why there is no reliable match", "text": output.why_no_reliable_match},
            {"key": "words", "title": "About your words", "text": output.about_your_words},
            {"key": "next", "title": "What you can do", "text": output.what_you_can_do},
            {"key": "help", "title": "When to get help", "text": output.when_to_get_help},
        ]
        for section in sections:
            section["text"] = clean_text(section["text"], FIELD_LIMIT)
        sections = [s for s in sections if s["text"]]
        # Only percentages quoted in the facts (the policy thresholds) may appear.
        if len(sections) < 3 or not self._checked([s["text"] for s in sections], facts):
            raise AIUnavailable("invalid_response")
        return sections

    def simplify_record(self, facts: dict[str, Any]) -> dict[str, Any]:
        """Simplified wording, one line per original item. Raises AIUnavailable on any violation."""
        from .openai_service import AIUnavailable

        output = self.gateway.structured(SimplifiedRecord, instructions=f"{BASE_POLICY}\n\n{SIMPLIFY_TASK}",
                                         payload={"record": facts}, purpose="simplify", max_output_tokens=1100)
        source_text = json.dumps(facts, ensure_ascii=False).lower()
        allowed_numbers = _source_numbers(source_text)

        def items(generated: list[str], original: list[str]) -> list[str]:
            if not original:
                return []
            lines = [clean_text(g, 240) for g in generated[: len(original)]]
            if len(lines) != len(original) or not all(lines):
                raise AIUnavailable("invalid_response")  # items must map one-to-one onto the source
            return lines

        result = {
            "overview": clean_text(output.overview, 600) if facts["description"] else "",
            "diet": items(output.diet, facts["diet"]),
            "precautions": items(output.precautions, facts["precautions"]),
            "lifestyle": items(output.lifestyle, facts["lifestyle"]),
            "terms": [
                {"term": clean_text(t.term, 60), "meaning": clean_text(t.meaning, 200)}
                for t in output.terms[:5]
                if clean_text(t.term, 60) and clean_text(t.term, 60).lower() in source_text
            ],
        }
        texts = [result["overview"], *result["diet"], *result["precautions"], *result["lifestyle"],
                 *(t["meaning"] for t in result["terms"])]
        for text in texts:
            if contains_dose(text) or not _source_numbers(text) <= allowed_numbers or unsupported_percentages(text, []):
                raise AIUnavailable("invalid_response")
        return result


__all__ = [
    "AIExplanationService", "MODEL_LIMITS_TEXT", "NOT_A_DIAGNOSIS", "allowed_percentages", "coverage_facts",
    "facts_hash", "local_coverage_explanation", "local_result_explanation", "record_facts", "result_facts",
]
