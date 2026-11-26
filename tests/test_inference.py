"""Inference with the deployed model: probabilities, ranking and representative cases."""
import numpy as np
import pytest

from tests.helpers import MALARIA_SYMPTOMS


def test_predict_proba_returns_a_distribution(services):
    prediction = services.predictor.predict(MALARIA_SYMPTOMS)
    assert prediction.probabilities.shape == (41,)
    assert prediction.probabilities.sum() == pytest.approx(1.0)
    assert np.all(prediction.probabilities >= 0)


def test_prediction_matches_model_predict(services):
    prediction = services.predictor.predict(MALARIA_SYMPTOMS)
    model = services.artifacts.model
    direct = model.predict(prediction.features.reshape(1, -1))[0]
    assert services.artifacts.label_encoder.inverse_transform([direct])[0] == prediction.top.label


def test_alternatives_are_sorted_by_probability(services):
    prediction = services.predictor.predict(["headache", "dizziness"])
    probabilities = [score.probability for score in prediction.ranking]
    assert probabilities == sorted(probabilities, reverse=True)
    assert [score.rank for score in prediction.ranking] == list(range(1, len(prediction.ranking) + 1))
    assert prediction.top.probability == pytest.approx(prediction.probabilities.max())


@pytest.mark.parametrize(
    ("symptoms", "expected"),
    [
        (MALARIA_SYMPTOMS, "Malaria"),
        (["continuous_sneezing", "shivering", "chills", "watering_from_eyes"], "Allergy"),
        (["stomach_pain", "acidity", "ulcers_on_tongue", "vomiting", "cough", "chest_pain"], "GERD"),
        (["itching", "skin_rash", "nodal_skin_eruptions", "dischromic_patches"], "Fungal infection"),
        (["fatigue", "weight_loss", "restlessness", "lethargy", "irregular_sugar_level", "polyuria", "increased_appetite", "excessive_hunger"], "Diabetes"),
    ],
)
def test_representative_cases(services, symptoms, expected):
    assert services.predictor.predict(symptoms).top.label == expected


def test_every_class_is_recovered_from_its_learned_profile(services):
    """End-to-end check of feature construction and label decoding for all 41 classes."""
    predictor = services.predictor
    for position, label in enumerate(services.artifacts.class_labels):
        profile = [key for key, _ in predictor.class_symptom_profile(position)]
        assert predictor.predict(profile).top.label == label


def test_display_names_are_cleaned(services):
    prediction = services.predictor.predict(["spinning_movements", "loss_of_balance", "unsteadiness"])
    labels = {score.label: score.display_name for score in prediction.ranking}
    assert labels.get("(vertigo) Paroymsal  Positional Vertigo") == "Vertigo (Paroxysmal Positional Vertigo)"


def test_empty_and_unknown_symptoms_are_rejected(services):
    with pytest.raises(ValueError):
        services.predictor.predict([])
    with pytest.raises(ValueError):
        services.predictor.predict(["brain_pain"])


def test_predictions_are_deterministic(services):
    first = services.predictor.predict(MALARIA_SYMPTOMS)
    second = services.predictor.predict(list(reversed(MALARIA_SYMPTOMS)))
    np.testing.assert_allclose(first.probabilities, second.probabilities)
