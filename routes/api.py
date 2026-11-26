"""Local model health endpoint."""
from flask import Blueprint, jsonify

from .helpers import get_services

bp = Blueprint("api", __name__, url_prefix="/api")


@bp.get("/health")
def health():
    services = get_services()
    artifacts = services.artifacts
    return jsonify(
        status="ok" if services.model_ready else "degraded",
        model_loaded=services.model_ready,
        disease_count=artifacts.n_classes if artifacts else 0,
        symptom_count=artifacts.n_binary_features if artifacts else 0,
        deployment_model=artifacts.info.deployment_model_name if artifacts else None,
    )
