"""Helpers shared by the blueprints: service access and view-model builders."""
from __future__ import annotations

from datetime import datetime
from typing import Any

from flask import current_app, session

from services import EXTENSION_KEY, ServiceRegistry
from services.coverage_service import CoverageAssessment, CoveragePolicy
from services.metrics_service import format_value
from services.ml_service import ENGINEERED_FEATURE_LABELS, model_display_name

AI_EXTENSION_KEY = "medrec_ai"
AI_SID_KEY = "ai_sid"
AI_CONSENT_KEY = "ai_consent"


class ModelUnavailable(RuntimeError):
    """Raised by views that need the ML model when it failed to load."""


def get_services() -> ServiceRegistry:
    return current_app.extensions[EXTENSION_KEY]


def assess_coverage(interpretation, evaluated) -> CoverageAssessment:
    """Confidence/coverage policy for a result (presentation only; works with AI disabled)."""
    policy = CoveragePolicy(current_app.config["MODEL_CONFIDENCE_THRESHOLD"], current_app.config["MODEL_ABSTENTION_THRESHOLD"])
    return policy.assess(evaluated.prediction.top.probability, len(evaluated.prediction.symptom_keys),
                         interpretation.unrecognized)


def get_assistant():
    """The AI facade when the server has AI assistance configured, otherwise None."""
    assistant = current_app.extensions.get(AI_EXTENSION_KEY)
    return assistant if assistant is not None and assistant.available else None


def ai_consented() -> bool:
    return get_assistant() is not None and bool(session.get(AI_CONSENT_KEY))


def current_ai_state():
    """The visitor's AI state, or None without consent (or after it expired)."""
    assistant = get_assistant()
    if assistant is None or not session.get(AI_CONSENT_KEY):
        return None
    return assistant.state(session.get(AI_SID_KEY))


def ensure_ai_state():
    """The visitor's AI state, recreated if consent is still valid but the state was lost
    (for example after a server restart or expiry). None without consent."""
    assistant = get_assistant()
    if assistant is None or not session.get(AI_CONSENT_KEY):
        return None
    state = assistant.state(session.get(AI_SID_KEY))
    if state is None:
        state = assistant.create_state()
        session[AI_SID_KEY] = state.sid
    return state


def ai_template_context() -> dict[str, Any]:
    assistant = get_assistant()
    return {
        "available": assistant is not None,
        "consent": assistant is not None and bool(session.get(AI_CONSENT_KEY)),
        "simplify": assistant is not None and assistant.simplify_enabled,
        "model": assistant.model_name if assistant is not None else None,
    }


def require_model() -> ServiceRegistry:
    services = get_services()
    if not services.model_ready:
        raise ModelUnavailable(services.load_error or "model not loaded")
    return services


def _format_timestamp(value: str | None) -> str | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value).strftime("%d %b %Y, %H:%M UTC")
    except ValueError:
        return value


def model_info(services: ServiceRegistry) -> dict[str, Any] | None:
    """Technical model card, assembled from the bundle and the exported metadata."""
    artifacts = services.artifacts
    if artifacts is None:
        return None
    metrics = services.metrics
    params = artifacts.model.get_params() if hasattr(artifacts.model, "get_params") else {}
    config = artifacts.info.training_config or metrics.metadata.get("training_config") or {}

    metric_rows = []
    for key, label, kind in (
        ("accuracy", "Top-1 accuracy", "pct"),
        ("balanced_accuracy", "Balanced accuracy", "pct"),
        ("macro_f1", "Macro F1", "pct"),
        ("top_3_accuracy", "Top-3 accuracy", "pct"),
        ("top_5_accuracy", "Top-5 accuracy", "pct"),
        ("log_loss", "Log loss", "decimal"),
        ("macro_roc_auc", "Macro ROC-AUC", "pct"),
    ):
        metric = metrics.get(key)
        if metric is not None:
            metric_rows.append({"label": label, "value": format_value(metric.value, kind), "source": metric.source})
    cv_mean, cv_std = metrics.value("cv_mean"), metrics.value("cv_std")
    if cv_mean is not None and cv_std is not None:
        splits, repeats = metrics.value("cv_splits"), metrics.value("cv_repeats")
        scheme = f" ({splits}-fold × {repeats})" if splits and repeats else ""
        metric_rows.append({"label": f"Repeated CV accuracy{scheme}", "value": f"{cv_mean * 100:.2f}% ± {cv_std * 100:.2f}%", "source": metrics.get("cv_mean").source})

    methodology = []
    if config.get("deduplicate_patterns"):
        methodology.append("Duplicate rows collapsed into unique symptom patterns before splitting")
    if config.get("test_pattern_fraction") is not None:
        methodology.append(f"Pattern-level hold-out split ({config['test_pattern_fraction']:.0%} of patterns held out)")
    if config.get("variants_per_pattern_train") is not None:
        methodology.append(
            f"{config['variants_per_pattern_train']} simulated patient variants per pattern, with "
            f"{config.get('p_symptom_dropout', 0):.0%} symptom dropout and {config.get('p_false_positive', 0):.1%} false positives"
        )
    if config.get("cv_splits"):
        methodology.append(f"Repeated stratified cross-validation ({config['cv_splits']} folds × {config.get('cv_repeats', 1)} repeats)")

    return {
        "deployment_model": model_display_name(artifacts.info.deployment_model_name),
        "deployment_key": artifacts.info.deployment_model_name,
        "model_class": artifacts.info.deployment_model_class,
        "params": {k: params[k] for k in ("alpha", "binarize", "fit_prior") if k in params},
        "n_features": artifacts.n_features,
        "n_symptoms": artifacts.n_binary_features,
        "engineered": [ENGINEERED_FEATURE_LABELS.get(n, n) for n in artifacts.hybrid_feature_names],
        "n_classes": artifacts.n_classes,
        "n_synonyms": len(artifacts.inference_synonyms),
        "schema_version": artifacts.info.schema_version,
        "created": _format_timestamp(artifacts.info.created_utc),
        "sklearn_version": artifacts.info.sklearn_version,
        "research_model": model_display_name(artifacts.info.research_model_name) if artifacts.info.research_model_name else None,
        "metrics": metric_rows,
        "methodology": methodology,
        "bundle_file": artifacts.source_path.name,
    }
