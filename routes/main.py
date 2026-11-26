"""Informational pages: home, model insights, how it works, about & safety."""
from __future__ import annotations

from flask import Blueprint, render_template

from .helpers import get_services, model_info

bp = Blueprint("main", __name__)

# Leaderboard columns offered in the comparison chart (all proportions, higher is better).
CHART_METRICS = (
    ("accuracy", "Accuracy"),
    ("balanced_accuracy", "Balanced accuracy"),
    ("macro_f1", "Macro F1"),
    ("top_3_accuracy", "Top-3 accuracy"),
    ("top_5_accuracy", "Top-5 accuracy"),
    ("macro_roc_auc", "Macro ROC-AUC"),
)


@bp.get("/")
def home():
    services = get_services()
    return render_template(
        "home.html",
        metrics=services.metrics,
        story=services.metrics.dataset_story(),
    )


@bp.get("/model-insights")
def model_insights():
    services = get_services()
    metrics = services.metrics
    shap = services.research.global_importance(15) if services.research else None
    tuning = metrics.metadata.get("tuning_reports") or (
        services.artifacts.info.tuning_reports if services.artifacts else {}
    )
    return render_template(
        "model_insights.html",
        metrics=metrics,
        story=metrics.dataset_story(),
        selection=metrics.selection_summary(),
        per_class_summary=metrics.per_class_summary(),
        shap=shap,
        tuning=tuning,
        info=model_info(services),
        coverage=services.knowledge.coverage() if services.knowledge else None,
        chart_metrics=CHART_METRICS,
    )


@bp.get("/how-it-works")
def how_it_works():
    services = get_services()
    return render_template("how_it_works.html", metrics=services.metrics)


@bp.get("/about")
def about():
    services = get_services()
    return render_template(
        "about.html",
        metrics=services.metrics,
        story=services.metrics.dataset_story(),
        diseases=services.knowledge.disease_names() if services.knowledge else [],
        coverage=services.knowledge.coverage() if services.knowledge else None,
        info=model_info(services),
    )
