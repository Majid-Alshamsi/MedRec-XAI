"""Explainable Machine Learning-Based Medication Recommendation System for Patients.

Development server:   python app.py
Production-like:      python serve.py   (or: waitress-serve --listen=127.0.0.1:5050 --call app:create_app)
"""
from __future__ import annotations

import logging
import secrets
from typing import Any

from flask import Flask, jsonify, render_template, request
from flask_wtf.csrf import CSRFError
from werkzeug.exceptions import HTTPException

from config import Config
from extensions import csrf, init_rate_limits
from routes import register_blueprints
from routes.helpers import AI_EXTENSION_KEY, ModelUnavailable, ai_template_context, get_services
from services import EXTENSION_KEY, build_services
from services.ai_service import AIAssistant
from services.metrics_service import format_value
from services.openai_service import suppress_provider_logs
from services.result_context import format_confidence

NAV_ITEMS = (
    ("main.home", "Home"),
    ("prediction.analyze", "Analyze Symptoms"),
    ("main.model_insights", "Model Insights"),
    ("main.how_it_works", "How It Works"),
    ("main.about", "About & Safety"),
)

CONTENT_SECURITY_POLICY = "; ".join((
    "default-src 'self'",
    "script-src 'self'",
    "style-src 'self' 'unsafe-inline'",
    "img-src 'self' data:",
    "font-src 'self' data:",
    "connect-src 'self'",
    "object-src 'none'",
    "base-uri 'self'",
    "form-action 'self'",
    "frame-ancestors 'none'",
))

NO_STORE_ENDPOINTS = {"prediction.result", "prediction.analyze_submit"}

ERROR_COPY = {
    400: ("Request could not be processed", "Something about that request was not valid. Please go back and try again."),
    403: ("Access denied", "You do not have permission to view this page."),
    405: ("Method not allowed", "This page cannot be used that way. Please use the navigation instead."),
    413: ("Request too large", "That request was larger than this application accepts. Please shorten your input."),
    429: ("Too many requests", "You have sent many requests in a short time. Please wait a minute and try again."),
}


def _configure_logging(app: Flask) -> None:
    level = getattr(logging, str(app.config.get("LOG_LEVEL", "INFO")).upper(), logging.INFO)
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(level=level, format="%(asctime)s %(levelname)-7s [%(name)s] %(message)s")
    root.setLevel(level)


def _wants_json() -> bool:
    return request.path.startswith("/api/")


def _register_error_handlers(app: Flask) -> None:
    def error_response(code: int, title: str, message: str, template: str = "error.html"):
        if _wants_json():
            return jsonify(status="error", code=code, message=message), code
        return render_template(template, code=code, title=title, message=message), code

    @app.errorhandler(CSRFError)
    def csrf_error(exc: CSRFError):
        app.logger.info("CSRF validation failed on %s", request.path)
        return error_response(
            400,
            "Your session has expired",
            "For your security, forms expire after a while. Please reload the page and try again.",
        )

    @app.errorhandler(ModelUnavailable)
    def model_unavailable(exc: ModelUnavailable):
        if _wants_json():
            return jsonify(status="model_unavailable", message="The prediction model is not available."), 503
        return render_template("model_unavailable.html"), 503

    @app.errorhandler(404)
    def not_found(exc: HTTPException):
        return error_response(404, "Page not found", "The page you were looking for does not exist.", "404.html")

    @app.errorhandler(HTTPException)
    def http_error(exc: HTTPException):
        code = exc.code or 500
        if code >= 500:
            return internal_error(exc)
        title, message = ERROR_COPY.get(code, (exc.name, exc.description or ""))
        return error_response(code, title, message)

    @app.errorhandler(500)
    def internal_error(exc: Exception):
        return error_response(
            500, "Something went wrong", "An unexpected error occurred. It has been logged.", "500.html"
        )

    @app.errorhandler(Exception)
    def unhandled(exc: Exception):
        app.logger.exception("Unhandled error on %s", request.path)
        return internal_error(exc)


def _register_template_helpers(app: Flask) -> None:
    app.jinja_env.trim_blocks = True
    app.jinja_env.lstrip_blocks = True
    app.add_template_filter(format_confidence, "confidence")
    app.add_template_filter(format_value, "metric")

    @app.template_filter("pct")
    def pct(value: Any, decimals: int = 1) -> str:
        if not isinstance(value, (int, float)):
            return "—"
        return f"{value * 100:.{decimals}f}%"

    @app.template_filter("signed")
    def signed(value: float, decimals: int = 3) -> str:
        return f"{value:+.{decimals}f}"

    @app.template_filter("thousands")
    def thousands(value: Any) -> str:
        return f"{value:,}" if isinstance(value, (int, float)) else str(value)

    @app.context_processor
    def inject_globals() -> dict[str, Any]:
        services = get_services()
        coverage = services.knowledge.coverage() if services.knowledge else None
        return {
            "nav_items": NAV_ITEMS,
            "system_status": {
                "model_ready": services.model_ready,
                "knowledge_ready": services.knowledge_ready,
                "knowledge_coverage": coverage,
            },
            "ai_assist": ai_template_context(),
        }


def _register_security_headers(app: Flask) -> None:
    @app.after_request
    def set_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "same-origin")
        response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        response.headers.setdefault("Content-Security-Policy", CONTENT_SECURITY_POLICY)
        if request.endpoint in NO_STORE_ENDPOINTS or request.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response


def create_app(config_object: type = Config, overrides: dict[str, Any] | None = None) -> Flask:
    """Application factory. The ML bundle is loaded exactly once, here."""
    app = Flask(__name__)
    app.config.from_object(config_object)
    if overrides:
        app.config.update(overrides)
    _configure_logging(app)

    if not app.config.get("SECRET_KEY"):
        app.config["SECRET_KEY"] = secrets.token_hex(32)
        app.logger.warning("FLASK_SECRET_KEY is not set: using a temporary key (sessions reset on restart).")

    csrf.init_app(app)
    app.extensions[EXTENSION_KEY] = build_services(app.config)
    # Optional AI assistance: inert unless OPENAI_ENABLED=true, a key is set and a visitor consents.
    suppress_provider_logs()
    app.extensions[AI_EXTENSION_KEY] = AIAssistant(app.config, app.extensions[EXTENSION_KEY])
    if app.config.get("OPENAI_ENABLED") and not app.config.get("OPENAI_API_KEY"):
        app.logger.warning("OPENAI_ENABLED is true but OPENAI_API_KEY is empty: AI assistance stays off.")

    register_blueprints(app)
    init_rate_limits(app)
    _register_error_handlers(app)
    _register_template_helpers(app)
    _register_security_headers(app)
    return app


if __name__ == "__main__":
    application = create_app()
    application.run(
        host=application.config["HOST"],
        port=application.config["PORT"],
        debug=application.config["DEBUG"],
    )
