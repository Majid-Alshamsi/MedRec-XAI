"""Flask extensions shared by the application factory."""
from flask import Flask
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from flask_wtf.csrf import CSRFProtect

csrf = CSRFProtect()

# endpoint -> config key holding its per-client limit. The AI endpoints share a separate limit.
RATE_LIMITED_ENDPOINTS = {
    "prediction.analyze_submit": "ANALYZE_RATE_LIMIT",
    "ai.explain": "AI_RATE_LIMIT",
    "ai.coverage_guidance": "AI_RATE_LIMIT",
    "ai.simplify": "AI_RATE_LIMIT",
    "ai.chat": "AI_RATE_LIMIT",
}


def init_rate_limits(app: Flask) -> Limiter:
    """Create a per-app limiter (its state is per instance) and wrap the expensive views."""
    limiter = Limiter(
        key_func=get_remote_address,
        app=app,
        default_limits=[],
        storage_uri=app.config.get("RATELIMIT_STORAGE_URI", "memory://"),
    )
    for endpoint, config_key in RATE_LIMITED_ENDPOINTS.items():
        view = app.view_functions[endpoint]
        app.view_functions[endpoint] = limiter.limit(app.config[config_key])(view)
    # The limit decorators only hold a weak reference, so the app must keep the limiter alive.
    app.extensions["medrec_limiter"] = limiter
    return limiter
