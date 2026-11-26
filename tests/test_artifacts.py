"""Artifact discovery, loading and strict validation of the deployment bundle."""
import joblib
import numpy as np
import pytest
from sklearn.naive_bayes import BernoulliNB

from services.artifact_service import (
    BUNDLE_FILENAME,
    ArtifactError,
    load_model_artifacts,
    locate_artifacts,
)
from tests.helpers import ROOT, make_app


def test_bundle_loads_once_at_startup(services):
    assert services.model_ready
    assert services.load_error is None
    assert services.artifacts.source_path.name == BUNDLE_FILENAME
    assert services.artifacts.load_warnings == []  # pickled with the pinned scikit-learn version


def test_deployment_model_type_is_discovered(services):
    artifacts = services.artifacts
    assert isinstance(artifacts.model, BernoulliNB)
    assert artifacts.info.deployment_model_name == "bernoulli_nb"
    assert artifacts.info.deployment_model_class == "sklearn.naive_bayes.BernoulliNB"
    assert artifacts.info.research_model_name == "lightgbm_tuned"


def test_symptom_vocabulary_has_132_symptoms(services):
    artifacts = services.artifacts
    assert len(artifacts.symptom_vocabulary) == 132
    assert sorted(artifacts.symptom_vocabulary.values()) == list(range(132))
    assert len(services.vocabulary) == 132
    assert len(artifacts.inference_synonyms) == 57


def test_feature_count_matches_model(services):
    artifacts = services.artifacts
    assert artifacts.model.n_features_in_ == 136
    assert len(artifacts.model_feature_names) == 136
    assert artifacts.hybrid_feature_names == ["symptom_count", "severity_weighted_sum", "severity_max", "severity_mean"]
    vector = services.predictor.build_features([0, 5])
    assert vector.shape == (136,)


def test_label_encoder_decodes_all_classes(services):
    artifacts = services.artifacts
    assert artifacts.n_classes == 41
    assert list(artifacts.label_encoder.classes_) == artifacts.class_labels
    assert "Malaria" in artifacts.class_labels


def test_locate_artifacts_finds_existing_export_folder():
    paths = locate_artifacts(ROOT)
    assert paths.bundle.is_file()
    assert paths.metadata is not None
    assert set(paths.tables) == {"headline_figures", "final_results_table", "model_leaderboard", "per_class_metrics"}


def test_missing_artifact_directory_gives_clear_error(tmp_path):
    with pytest.raises(ArtifactError, match=BUNDLE_FILENAME):
        locate_artifacts(tmp_path, str(tmp_path / "nowhere"))


def test_missing_bundle_keys_are_reported_by_name(tmp_path):
    broken = tmp_path / BUNDLE_FILENAME
    joblib.dump({"deployment_model": None, "classes": []}, broken)
    with pytest.raises(ArtifactError) as excinfo:
        load_model_artifacts(broken)
    message = str(excinfo.value)
    for key in ("label_encoder", "symptom_vocabulary", "knowledge_base", "severity_vector"):
        assert key in message


def test_app_degrades_gracefully_when_artifacts_are_missing(tmp_path):
    app = make_app(ARTIFACTS_DIR=str(tmp_path))
    client = app.test_client()
    assert client.get("/").status_code == 200
    response = client.get("/analyze")
    assert response.status_code == 503
    assert "prediction model is unavailable" in response.get_data(as_text=True)
    health = client.get("/api/health").get_json()
    assert health["model_loaded"] is False and health["status"] == "degraded"


def test_engineered_features_follow_training_formula(services):
    vocab = services.vocabulary
    keys = ["high_fever", "chills", "headache"]
    indices = vocab.indices_for(keys)
    severities = services.artifacts.severity_vector[indices]
    vector = services.predictor.build_features(indices)
    assert vector[:132].sum() == 3
    np.testing.assert_allclose(
        vector[132:], [3, severities.sum(), severities.max(), severities.mean()]
    )


def test_duplicate_fluid_overload_column_is_routed_to_informative_column(services):
    """The vocabulary redirect is justified by the model's own learned training counts."""
    counts = services.artifacts.model.feature_count_.sum(axis=0)
    duplicate = services.artifacts.symptom_vocabulary["fluid_overload"]
    informative = services.artifacts.symptom_vocabulary["fluid_overload1"]
    assert counts[informative] > counts[duplicate]
    assert services.vocabulary.resolve("fluid overload") == "fluid_overload1"
