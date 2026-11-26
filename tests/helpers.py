"""Test helpers for the local application factory."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import create_app  # noqa: E402
from config import TestingConfig  # noqa: E402

MALARIA_SYMPTOMS = ["high_fever", "chills", "headache", "vomiting"]

# AI switched on with a dummy key; the fixtures always replace the gateway with a fake.
AI_OVERRIDES = {"OPENAI_ENABLED": True, "OPENAI_API_KEY": "test-key-not-real", "AI_SIMPLIFY_DATASET": True}


def make_app(**overrides):
    """Build an app on the real exported artifacts."""
    return create_app(TestingConfig, overrides=overrides)


def make_ai_app(gateway, **overrides):
    """An AI-enabled app whose facade uses ``gateway`` (a FakeGateway)."""
    from services import EXTENSION_KEY
    from services.ai_service import AIAssistant

    app = make_app(**{**AI_OVERRIDES, **overrides})
    app.extensions["medrec_ai"] = AIAssistant(app.config, app.extensions[EXTENSION_KEY], gateway=gateway)
    return app


def consent(client, text="itching, skin rash", **form):
    """Submit the analyze form with AI assistance switched on."""
    return client.post("/analyze", data={"symptom_text": text, "ai_consent": "yes", **form})
