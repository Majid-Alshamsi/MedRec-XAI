"""Opt-in live checks against the real OpenAI API (a few requests, a fraction of a cent).

Run with:   set MEDREC_LIVE_OPENAI=1   (PowerShell: $env:MEDREC_LIVE_OPENAI="1")
            .venv\\Scripts\\python.exe -m pytest -m live -q
Requires OPENAI_ENABLED=true and OPENAI_API_KEY in .env. Skipped otherwise.
"""
import os

import pytest

from config import Config

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.getenv("MEDREC_LIVE_OPENAI") != "1", reason="set MEDREC_LIVE_OPENAI=1 to call the real API"),
    pytest.mark.skipif(not (Config.OPENAI_ENABLED and Config.OPENAI_API_KEY), reason="OpenAI is not configured in .env"),
]


@pytest.fixture(scope="module")
def live():
    from app import create_app
    from services import EXTENSION_KEY

    app = create_app(Config)
    assistant = app.extensions["medrec_ai"]
    assert assistant.available
    return app, assistant, app.extensions[EXTENSION_KEY]


def test_live_symptom_interpretation(live):
    app, assistant, services = live
    text = "My head is pounding, I'm shaking because I feel cold, and my whole body feels hot."
    state = assistant.create_state()
    proposal = assistant.propose_symptoms(state, text, services.parser.parse(text), [])
    keys = {c.key for c in proposal.candidates} | {o["key"] for q in proposal.questions for o in q.options}
    assert keys and keys <= set(services.vocabulary.symptoms)  # only official keys survive validation
    assert "headache" in keys


def test_live_explanation_is_grounded(live):
    app, assistant, services = live
    from routes.helpers import assess_coverage
    from services.ai_explanation_service import result_facts
    from services.analysis_service import Interpretation

    interpretation = Interpretation(recognized=["high_fever", "chills", "headache", "vomiting"], input_kind="list")
    evaluated = services.analysis.evaluate(interpretation.recognized)
    with app.test_request_context():
        coverage = assess_coverage(interpretation, evaluated)
    facts = result_facts(interpretation, evaluated, coverage, services.vocabulary)
    result = assistant.explain_result(assistant.create_state(), facts)
    assert result["sections"] and "Malaria" in result["sections"][0]["text"]
    # Either the AI answer passed every grounding check, or the local summary was used instead.
    assert result["source"] in {"ai", "local"}
