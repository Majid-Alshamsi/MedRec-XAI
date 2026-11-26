"""Confidence (0.95) and coverage policy: presentation changes only, model output untouched."""
import pytest
from markupsafe import escape

from services.coverage_service import INSUFFICIENT, LOW_CONFIDENCE, SUPPORTED, CoveragePolicy
from services.result_context import format_confidence
from tests.helpers import make_app


@pytest.mark.parametrize(("probability", "recognized", "unmapped", "status"), [
    (0.99, 4, (), SUPPORTED),
    (0.95, 2, (), SUPPORTED),
    (0.9006, 4, (), LOW_CONFIDENCE),
    (0.9006, 4, ("zebra",), LOW_CONFIDENCE),  # some unmapped words do not make a result unusable
    (0.49, 3, (), INSUFFICIENT),
    (0.99, 1, ("ears ringing",), INSUFFICIENT),  # most of the description could not be represented
    (0.99, 1, ("a", "b"), INSUFFICIENT),
])
def test_policy(probability, recognized, unmapped, status):
    assessment = CoveragePolicy(0.95, 0.5).assess(probability, recognized, unmapped)
    assert assessment.status == status
    assert assessment.category == ("B" if status == INSUFFICIENT else "A")
    assert bool(assessment.reasons()) == (status == INSUFFICIENT)


def test_abstention_threshold_never_exceeds_confidence_threshold():
    assert CoveragePolicy(0.6, 0.9).abstention_threshold == 0.6


def test_default_threshold_is_095(app):
    assert app.config["MODEL_CONFIDENCE_THRESHOLD"] == 0.95 and app.config["MODEL_ABSTENTION_THRESHOLD"] == 0.5


def test_low_confidence_result_is_not_presented_as_a_conclusion(client, services):
    client.post("/analyze", data={"symptom_text": "high fever, chills, headache, vomiting"})
    page = client.get("/result").get_data(as_text=True)
    assert "Below the 95% confidence threshold" in page
    assert "Treat Malaria as one possibility to compare with the alternatives below, not as a conclusion" in page
    assert "High model confidence" not in page
    # Probabilities and alternatives are unchanged and still shown.
    prediction = services.predictor.predict(["high_fever", "chills", "headache", "vomiting"])
    for score in prediction.ranking[:4]:
        assert score.display_name in page and str(escape(format_confidence(score.probability))) in page


def test_high_confidence_result_keeps_the_original_presentation(client):
    client.post("/analyze", data={"symptom_text": "Continuous sneezing, shivering, chills, watering from eyes"})
    page = client.get("/result").get_data(as_text=True)
    assert "High model confidence" in page and "below the 95%" not in page.lower()
    assert "Model Prediction" in page and "Medication Information from the Dataset" in page


def test_threshold_is_configurable():
    client = make_app(MODEL_CONFIDENCE_THRESHOLD=0.80).test_client()
    client.post("/analyze", data={"symptom_text": "high fever, chills, headache, vomiting"})
    assert "High model confidence" in client.get("/result").get_data(as_text=True)


def test_insufficient_evidence_is_shown_without_a_fake_prediction(client, services):
    """Category B: no condition is presented as the match; nothing is fabricated."""
    client.post("/analyze", data={"symptom_text": "itching, banana, teleport"})
    page = client.get("/result").get_data(as_text=True)
    assert "We Couldn&#39;t Reliably Match Your Symptoms" in page or "We Couldn't Reliably Match Your Symptoms" in page
    assert "Model Prediction" not in page and "Closest model match" in page
    assert "Medication Information from the Dataset" not in page  # no dataset advice for an unreliable match
    assert page.count("<h1") == 1
    # The ranking shown is still the real model output, kept for transparency.
    prediction = services.predictor.predict(["itching"])
    assert str(escape(format_confidence(prediction.top.probability))) in page


def test_red_flag_symptoms_show_urgent_care_guidance(client):
    client.post("/analyze", data={"symptom_text": "Stomach pain, acidity, ulcers on tongue, vomiting, cough, chest pain"})
    page = client.get("/result").get_data(as_text=True)
    assert "Some reported symptoms can need urgent care" in page and "chest pain" in page
    client.post("/analyze", data={"symptom_text": "itching, skin rash"})
    assert "can need urgent care" not in client.get("/result").get_data(as_text=True)


def test_coverage_effect_on_learned_profiles(services):
    """Document the coverage effect: every class's learned symptom profile clears 0.95."""
    policy = CoveragePolicy(0.95, 0.5)
    statuses = []
    for position in range(len(services.artifacts.class_labels)):
        keys = [key for key, _ in services.predictor.class_symptom_profile(position)]
        prediction = services.predictor.predict(keys)
        statuses.append(policy.assess(prediction.top.probability, len(keys)).status)
    assert statuses.count(SUPPORTED) == 41
