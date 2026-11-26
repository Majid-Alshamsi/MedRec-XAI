"""Shared fixtures. Tests run against the real exported bundle and local pipeline."""
from __future__ import annotations

import pytest

from services import EXTENSION_KEY
from services.ai_service import AIAssistant
from tests.fakes import FakeGateway
from tests.helpers import AI_OVERRIDES, MALARIA_SYMPTOMS, make_app


@pytest.fixture(autouse=True)
def _no_real_api_calls(request, monkeypatch):
    """Only tests marked ``live`` may construct a real OpenAI client."""
    if request.node.get_closest_marker("live") is None:
        def blocked(*args, **kwargs):
            raise RuntimeError("Real OpenAI calls are disabled in the test suite")
        monkeypatch.setattr("openai.OpenAI", blocked)


@pytest.fixture(scope="session")
def app():
    return make_app()


@pytest.fixture()
def client(app):
    return app.test_client()


@pytest.fixture(scope="session")
def services(app):
    return app.extensions[EXTENSION_KEY]


@pytest.fixture(scope="session")
def malaria_result(services):
    return services.analysis.evaluate(MALARIA_SYMPTOMS)


# --- Optional AI layer (always with a fake gateway) ----------------------------------------
@pytest.fixture(scope="session")
def ai_app():
    return make_app(**AI_OVERRIDES)


@pytest.fixture()
def fake_gateway(ai_app):
    """A fresh fake gateway and a fresh AI facade (and therefore an empty state store)."""
    gateway = FakeGateway()
    ai_app.extensions["medrec_ai"] = AIAssistant(ai_app.config, ai_app.extensions[EXTENSION_KEY], gateway=gateway)
    return gateway


@pytest.fixture()
def ai_client(ai_app, fake_gateway):
    return ai_app.test_client()
