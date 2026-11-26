"""Ask MedRec AI: an educational chat about the *current* result only.

The context is rebuilt on the server from the session's own result; the browser never supplies
it. Urgent and prescribing requests are answered locally without calling the API. Answers that
quote percentages not present in the context, or that look like dosing instructions, are replaced.
"""
from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from .ai_safety_service import (
    BASE_POLICY, NOT_GROUNDED_REPLY, PRESCRIBING_REPLY, URGENT_REPLY, claims_personal_probability, clean_text,
    contains_dose, redact, triage, unsupported_percentages,
)
from .ai_explanation_service import allowed_percentages
from .knowledge_service import DiseaseInfo

HISTORY_MESSAGES = 6
ANSWER_LIMIT = 1400

Topic = Literal["model_ranking", "model_evidence", "dataset", "system_limits", "general_information", "safety"]
TOPIC_LABELS = {
    "model_ranking": "Model ranking",
    "model_evidence": "Exact model evidence",
    "dataset": "Project dataset",
    "system_limits": "System limits",
    "general_information": "General information",
    "safety": "Safety guidance",
}


class ChatAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    answer: str
    grounded_in: list[Topic]
    outside_scope: bool


CHAT_TASK = """Task: answer the person's question about their MedRec result, using only "context".
- Be brief (at most about 120 words), plain and kind.
- For why-questions, explain the model's comparison using the evidence in context.comparison.
- Dataset content (context.dataset) is general reference information from the project, not clinically reviewed advice: you may say what it lists, but never recommend a medicine, dose or schedule, and never say that someone should take something.
- If the question is about a condition, symptom or topic that is not in the context, or asks whether the person has a disease, explain that MedRec can only rank its 41 supported conditions from the symptoms it received and cannot judge anything else; set outside_scope to true. Never estimate a probability yourself.
- If the person describes severe, sudden or worsening symptoms, advise urgent professional or emergency care first.
- grounded_in: the context parts you used."""


def dataset_facts(disease: DiseaseInfo, reviewed: bool) -> dict[str, Any]:
    return {
        "condition": disease.display_name,
        "status": "project dataset, reviewed by the project team" if reviewed else "project dataset, not clinically reviewed",
        "description": disease.description or "not available in the project dataset",
        "medications_listed": disease.medications or "not available in the project dataset",
        "diet": disease.diets or "not available in the project dataset",
        "precautions": disease.precautions or "not available in the project dataset",
        "workout_and_lifestyle": disease.workouts or "not available in the project dataset",
        "note": "Listed medications are general dataset entries, never a prescription.",
    }


def suggested_questions(facts: dict[str, Any], insufficient: bool) -> list[str]:
    """Starter questions built locally from the actual result."""
    words = facts.get("words_that_could_not_be_used") or facts.get("words_not_recognized") or []
    if insufficient:
        questions = ["Why couldn't the model match my symptoms?", "What information does this system use?",
                     "What should I do next?"]
        if words:
            questions.insert(1, f"Why can't the model recognize “{words[0][:40]}”?")
        return questions
    ranking = facts.get("ranking_top5") or []
    top = ranking[0]["condition"] if ranking else "this condition"
    questions = [f"Why did the model choose {top}?"]
    if len(ranking) > 1:
        questions.append(f"Why was {ranking[1]['condition']} second?")
    questions += [
        f"What does {ranking[0]['model_probability']} mean?" if ranking else "What does the percentage mean?",
        "Which reported symptoms affected the result?",
        "What does the dataset say about precautions?",
        "What information does this system use?",
    ]
    if words:
        questions.append(f"Why can't the model recognize “{words[0][:40]}”?")
    return questions


class AIChatService:
    def __init__(self, gateway, max_turns: int = 8, max_message_length: int = 500) -> None:
        self.gateway = gateway
        self.max_turns = max_turns
        self.max_message_length = max_message_length
        self.instructions = f"{BASE_POLICY}\n\n{CHAT_TASK}"

    def normalize_message(self, message: Any) -> str | None:
        if not isinstance(message, str):
            return None
        message = re.sub(r"\s+", " ", message).strip()
        if not 1 <= len(message) <= self.max_message_length:
            return None
        return message

    def reply(self, state, context: dict[str, Any], message: str) -> dict[str, Any]:
        """Answer one message. The caller holds ``state.lock`` and has checked the turn limit."""
        from .openai_service import AIUnavailable

        kind = triage(message)
        if kind == "urgent":
            answer = {"text": URGENT_REPLY, "topics": [TOPIC_LABELS["safety"]], "source": "local", "notice": True}
        elif kind == "prescribing":
            answer = {"text": PRESCRIBING_REPLY, "topics": [TOPIC_LABELS["safety"]], "source": "local", "notice": True}
        else:
            payload = {
                "context": context,
                "conversation_so_far": state.chat[-HISTORY_MESSAGES:],
                "question": redact(message),
            }
            output = self.gateway.structured(ChatAnswer, instructions=self.instructions, payload=payload,
                                             purpose="chat", max_output_tokens=600)
            text = clean_text(output.answer, ANSWER_LIMIT)
            if not text:
                raise AIUnavailable("invalid_response")
            grounded = True
            if (unsupported_percentages(text, allowed_percentages(context)) or contains_dose(text)
                    or claims_personal_probability(text)):
                text, grounded = NOT_GROUNDED_REPLY, False
            topics = [TOPIC_LABELS[t] for t in dict.fromkeys(output.grounded_in) if t in TOPIC_LABELS]
            answer = {"text": text, "topics": topics if grounded else [], "source": "ai",
                      "notice": bool(output.outside_scope) or not grounded}
        state.chat.append({"role": "user", "text": clean_text(redact(message), 400)})
        state.chat.append({"role": "assistant", "text": clean_text(answer["text"], 400)})
        state.chat_turns += 1
        answer["remaining"] = max(0, self.max_turns - state.chat_turns)
        return answer
