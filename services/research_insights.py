"""Research SHAP analysis using the LightGBM explanation model stored in the bundle.

These values explain the LightGBM *research* model, never the deployed Bernoulli Naive Bayes
model, and are shown only on the Model Insights page. They are computed with LightGBM's built-in
TreeSHAP (``pred_contrib=True``), so the separate ``shap`` package is not required.

The research notebook's SHAP sample was not exported, so the analysis runs on one representative
symptom profile per disease: the symptoms that appear in at least half of that disease's training
records (read from the deployed model's learned feature probabilities).
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Any

import numpy as np

from .ml_service import ENGINEERED_FEATURE_LABELS, PredictionService, model_display_name

logger = logging.getLogger(__name__)

PROFILE_THRESHOLD = 0.5


class ResearchShapService:
    def __init__(self, predictor: PredictionService, research_model: Any, research_model_name: str | None) -> None:
        self.predictor = predictor
        self.research_model = research_model
        self.research_model_name = research_model_name
        self._lock = threading.Lock()
        self._cache: dict[str, Any] | None = None

    @property
    def available(self) -> bool:
        booster = getattr(self.research_model, "booster_", None)
        return booster is not None and hasattr(self.predictor.model, "feature_log_prob_")

    def global_importance(self, top_n: int = 15) -> dict[str, Any] | None:
        if not self.available:
            return None
        with self._lock:
            if self._cache is None:
                try:
                    self._cache = self._compute()
                except Exception:  # research panel is optional; never break the page
                    logger.exception("Research SHAP computation failed")
                    self._cache = {"error": True}
        if self._cache.get("error"):
            return None
        result = dict(self._cache)
        result["features"] = self._cache["features"][:top_n]
        return result

    def _compute(self) -> dict[str, Any]:
        started = time.perf_counter()
        predictor = self.predictor
        artifacts = predictor.artifacts
        n_classes = artifacts.n_classes
        n_features = artifacts.n_features

        profiles, class_positions = [], []
        for position in range(n_classes):
            keys = [key for key, _ in predictor.class_symptom_profile(position, PROFILE_THRESHOLD)]
            if keys:
                profiles.append(predictor.build_features(predictor.vocabulary.indices_for(keys)))
                class_positions.append(position)
        X = np.vstack(profiles)

        raw = np.asarray(self.research_model.booster_.predict(X, pred_contrib=True))
        research_classes = list(getattr(self.research_model, "classes_", range(n_classes)))
        contributions = raw.reshape(len(X), len(research_classes), n_features + 1)

        deployed_classes = list(predictor.model.classes_)
        own_class = [research_classes.index(deployed_classes[p]) for p in class_positions]
        own = contributions[np.arange(len(X)), own_class, :n_features]
        importance = np.abs(own).mean(axis=0)

        n_binary = artifacts.n_binary_features
        features = []
        for index in np.argsort(-importance):
            if importance[index] <= 0:
                continue
            if index < n_binary:
                label, kind = predictor.vocabulary.label_for_index(int(index)), "symptom"
            else:
                name = artifacts.model_feature_names[index]
                label, kind = ENGINEERED_FEATURE_LABELS.get(name, name), "engineered"
            features.append({"label": label, "kind": kind, "mean_abs_shap": float(importance[index])})

        max_value = features[0]["mean_abs_shap"] if features else 1.0
        for item in features:
            item["width"] = round(item["mean_abs_shap"] / max_value * 100, 1)

        engineered_ranks = [i + 1 for i, f in enumerate(features) if f["kind"] == "engineered"]
        elapsed = time.perf_counter() - started
        logger.info("Research SHAP analysis computed in %.2f s (%d profiles)", elapsed, len(X))
        return {
            "model_name": model_display_name(self.research_model_name),
            "n_profiles": len(X),
            "n_ranked": len(features),
            "features": features,
            "engineered_ranks": engineered_ranks,
            "seconds": elapsed,
        }
