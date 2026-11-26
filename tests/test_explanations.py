"""The explanation must be faithful to the deployed Bernoulli Naive Bayes model."""
import numpy as np
import pytest

from services.explanation_service import ExplanationService, strength_label


def test_explanation_reproduces_model_log_odds(services, malaria_result):
    explanation, prediction = malaria_result.explanation, malaria_result.prediction
    model = services.artifacts.model
    jll = model.predict_joint_log_proba(prediction.features.reshape(1, -1))[0]
    a, b = prediction.top.position, prediction.runner_up.position
    assert explanation.log_odds == pytest.approx(jll[a] - jll[b], abs=1e-9)
    assert explanation.log_odds == pytest.approx(
        np.log(prediction.top.probability) - np.log(prediction.runner_up.probability), abs=1e-6
    )
    assert explanation.is_consistent


def test_totals_add_up(malaria_result):
    e = malaria_result.explanation
    total = e.reported_total + e.unreported_total + e.engineered_total + e.prior_difference
    assert total == pytest.approx(e.log_odds, abs=1e-9)


def test_compares_prediction_with_runner_up(malaria_result):
    e, prediction = malaria_result.explanation, malaria_result.prediction
    assert e.predicted.label == prediction.ranking[0].label == "Malaria"
    assert e.runner_up.label == prediction.ranking[1].label


def test_reported_features_are_exactly_the_present_symptoms(malaria_result):
    e = malaria_result.explanation
    assert {c.key for c in e.reported} == set(malaria_result.prediction.symptom_keys)
    assert all(c.present for c in e.reported)
    assert all(not c.present for c in e.unreported)
    contributions = [c.contribution for c in e.reported]
    assert contributions == sorted(contributions, reverse=True)


def test_contributions_use_the_models_learned_probabilities(services, malaria_result):
    model = services.artifacts.model
    a, b = malaria_result.prediction.top.position, malaria_result.prediction.runner_up.position
    for c in malaria_result.explanation.reported:
        expected = model.feature_log_prob_[a, c.index] - model.feature_log_prob_[b, c.index]
        assert c.contribution == pytest.approx(expected)
        assert c.p_predicted == pytest.approx(np.exp(model.feature_log_prob_[a, c.index]))


@pytest.mark.parametrize("seed", range(25))
def test_decomposition_holds_for_random_inputs(services, seed):
    rng = np.random.default_rng(seed)
    keys = list(rng.choice(services.vocabulary.prompt_vocabulary(), size=int(rng.integers(1, 9)), replace=False))
    result = services.analysis.evaluate(keys)
    assert result.explanation.is_consistent


def test_absent_symptom_evidence_is_explained(malaria_result):
    """For this input every reported symptom favours Typhoid; absent ones decide the result."""
    e = malaria_result.explanation
    assert e.reported_total < 0 < e.unreported_total
    assert "not reported" in e.summary
    assert any(c.key == "fatigue" and c.supports_prediction for c in e.unreported)


def test_engineered_features_carry_almost_no_weight_after_binarization(malaria_result):
    e = malaria_result.explanation
    assert len(e.engineered) == 4
    assert all(abs(c.contribution) < 0.05 for c in e.engineered)
    assert all(c.present for c in e.engineered)


def test_explainer_refuses_models_it_cannot_explain_faithfully(services):
    class Wrapper:
        def __init__(self, predictor, model):
            self.model, self.vocabulary, self.artifacts = model, predictor.vocabulary, predictor.artifacts

    research = services.artifacts.research_model
    explainer = ExplanationService(Wrapper(services.predictor, research))
    assert explainer.supported is False
    assert explainer.explain(services.predictor.predict(["headache"])) is None


@pytest.mark.parametrize(
    ("value", "label"),
    [(4.0, "very strong"), (-2.0, "strong"), (0.7, "moderate"), (0.2, "slight"), (0.01, "minimal")],
)
def test_strength_labels(value, label):
    assert strength_label(value) == label
