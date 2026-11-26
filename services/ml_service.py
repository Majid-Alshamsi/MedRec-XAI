"""Feature construction and inference with the deployed classifier.

The 136-feature input is rebuilt exactly as during training: 132 binary symptom indicators
followed by the engineered severity features named in the bundle (symptom_count,
severity_weighted_sum, severity_max, severity_mean), all on their raw, unscaled scale.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np

from .artifact_service import ArtifactError, ModelArtifacts
from .symptom_parser import SymptomVocabulary

logger = logging.getLogger(__name__)

DEFAULT_TOP_K = 5


def _symptom_count(present: np.ndarray, severities: np.ndarray) -> float:
    return float(present.size)


def _severity_weighted_sum(present: np.ndarray, severities: np.ndarray) -> float:
    return float(severities[present].sum()) if present.size else 0.0


def _severity_max(present: np.ndarray, severities: np.ndarray) -> float:
    return float(severities[present].max()) if present.size else 0.0


def _severity_mean(present: np.ndarray, severities: np.ndarray) -> float:
    return float(severities[present].mean()) if present.size else 0.0


ENGINEERED_FEATURE_BUILDERS: dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
    "symptom_count": _symptom_count,
    "severity_weighted_sum": _severity_weighted_sum,
    "severity_max": _severity_max,
    "severity_mean": _severity_mean,
}

ENGINEERED_FEATURE_LABELS = {
    "symptom_count": "Number of reported symptoms",
    "severity_weighted_sum": "Total symptom severity",
    "severity_max": "Highest symptom severity",
    "severity_mean": "Average symptom severity",
}

MODEL_DISPLAY_NAMES = {
    "bernoulli_nb": "Bernoulli Naive Bayes",
    "stacking_ensemble": "Stacking Ensemble",
    "soft_voting_ensemble": "Soft-Voting Ensemble",
    "logistic_regression": "Logistic Regression",
    "mlp_neural_net": "MLP Neural Network",
    "catboost": "CatBoost",
    "linear_svc_calibrated": "Linear SVC (calibrated)",
    "lightgbm_tuned": "LightGBM (tuned)",
    "sgd_logistic": "SGD Logistic Regression",
    "xgboost_tuned": "XGBoost (tuned)",
    "svc_rbf": "SVC (RBF kernel)",
    "lightgbm": "LightGBM",
    "knn_distance": "k-NN (distance-weighted)",
    "extra_trees": "Extra Trees",
    "xgboost": "XGBoost",
    "hist_gradient_boosting": "Histogram Gradient Boosting",
    "linear_discriminant": "Linear Discriminant Analysis",
    "random_forest": "Random Forest",
    "decision_tree": "Decision Tree",
}


def model_display_name(name: str | None) -> str:
    if not name:
        return "Unknown model"
    return MODEL_DISPLAY_NAMES.get(name, name.replace("_", " ").title())


@dataclass(frozen=True)
class ClassScore:
    position: int  # column in predict_proba output (model.classes_ order)
    label: str  # raw model label
    display_name: str
    probability: float
    rank: int


@dataclass(frozen=True)
class Prediction:
    symptom_keys: tuple[str, ...]
    symptom_indices: tuple[int, ...]
    features: np.ndarray  # shape (n_features,)
    probabilities: np.ndarray  # shape (n_classes,), model.classes_ order
    ranking: tuple[ClassScore, ...]
    latency_ms: float

    @property
    def top(self) -> ClassScore:
        return self.ranking[0]

    @property
    def runner_up(self) -> ClassScore:
        return self.ranking[1]

    @property
    def alternatives(self) -> tuple[ClassScore, ...]:
        return self.ranking[1:]


class PredictionService:
    def __init__(
        self,
        artifacts: ModelArtifacts,
        vocabulary: SymptomVocabulary,
        display_name: Callable[[str], str] = str,
    ) -> None:
        self.artifacts = artifacts
        self.model = artifacts.model
        self.vocabulary = vocabulary
        self.display_name = display_name
        self.class_labels = artifacts.class_labels
        self._severities = np.asarray(artifacts.severity_vector, dtype=float)
        self._n_binary = artifacts.n_binary_features

        unsupported = [n for n in artifacts.hybrid_feature_names if n not in ENGINEERED_FEATURE_BUILDERS]
        if unsupported:
            raise ArtifactError(
                f"The bundle uses engineered features this application cannot rebuild: {unsupported}. "
                f"Supported: {sorted(ENGINEERED_FEATURE_BUILDERS)}"
            )
        self._engineered = [ENGINEERED_FEATURE_BUILDERS[n] for n in artifacts.hybrid_feature_names]
        if self._n_binary + len(self._engineered) != artifacts.n_features:
            raise ArtifactError("Feature layout does not add up to the model's expected input size.")

    @property
    def n_features(self) -> int:
        return self.artifacts.n_features

    def build_features(self, symptom_indices: Iterable[int]) -> np.ndarray:
        """Return the (n_features,) input vector for a set of present symptom columns."""
        present = np.array(sorted(set(int(i) for i in symptom_indices)), dtype=int)
        if present.size and (present.min() < 0 or present.max() >= self._n_binary):
            raise ValueError("Symptom index out of range.")
        vector = np.zeros(self.artifacts.n_features, dtype=float)
        vector[present] = 1.0
        for offset, builder in enumerate(self._engineered):
            vector[self._n_binary + offset] = builder(present, self._severities)
        return vector

    def predict(self, symptom_keys: Iterable[str], top_k: int = DEFAULT_TOP_K) -> Prediction:
        keys = tuple(dict.fromkeys(symptom_keys))
        if not keys:
            raise ValueError("At least one recognized symptom is required for a prediction.")
        unknown = [k for k in keys if k not in self.vocabulary]
        if unknown:
            raise ValueError(f"Unknown symptom keys: {unknown}")
        indices = tuple(self.vocabulary.info(k).index for k in keys)

        started = time.perf_counter()
        features = self.build_features(indices)
        probabilities = self.model.predict_proba(features.reshape(1, -1))[0]
        latency_ms = (time.perf_counter() - started) * 1000

        # Stable sort: ties are broken by class order, so results are deterministic.
        order = np.argsort(-probabilities, kind="stable")[: max(2, top_k)]
        ranking = tuple(
            ClassScore(
                position=int(pos),
                label=self.class_labels[pos],
                display_name=self.display_name(self.class_labels[pos]),
                probability=float(probabilities[pos]),
                rank=rank,
            )
            for rank, pos in enumerate(order, start=1)
        )
        logger.info("Prediction completed in %.2f ms (symptoms=%d)", latency_ms, len(keys))
        return Prediction(
            symptom_keys=keys,
            symptom_indices=indices,
            features=features,
            probabilities=probabilities,
            ranking=ranking,
            latency_ms=latency_ms,
        )

    def class_symptom_profile(self, position: int, threshold: float = 0.5) -> list[tuple[str, float]]:
        """Symptoms the model learned as typical for a class: P(symptom | class) >= threshold.

        Only meaningful for models exposing per-class Bernoulli feature probabilities.
        """
        log_prob = getattr(self.model, "feature_log_prob_", None)
        if log_prob is None:
            return []
        probs = np.exp(log_prob[position, : self._n_binary])
        profile = [
            (self.vocabulary.by_index(i).key, float(probs[i]))
            for i in np.argsort(-probs)
            if probs[i] >= threshold and self.vocabulary.by_index(i).selectable
        ]
        return profile
