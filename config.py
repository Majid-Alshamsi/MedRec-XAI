"""Application configuration, read from environment variables (a local .env file is supported)."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=False)


def _env_str(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_number(name: str, default: float, cast=float):
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return cast(raw.strip())
    except ValueError:
        return default


def _env_fraction(name: str, default: float) -> float:
    return min(1.0, max(0.0, _env_number(name, default)))


class Config:
    BASE_DIR = BASE_DIR

    # Flask / security
    SECRET_KEY = _env_str("FLASK_SECRET_KEY") or None  # a random per-process key is generated when unset
    SESSION_COOKIE_NAME = "medrec_session"
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    SESSION_COOKIE_SECURE = _env_bool("SESSION_COOKIE_SECURE", False)
    MAX_CONTENT_LENGTH = 64 * 1024
    WTF_CSRF_TIME_LIMIT = 2 * 60 * 60

    # Artifacts (auto-discovered when ARTIFACTS_DIR is empty)
    ARTIFACTS_DIR = _env_str("ARTIFACTS_DIR") or None

    # Input limits
    MAX_SYMPTOM_TEXT_LENGTH = 1000
    MAX_SELECTED_SYMPTOMS = 40

    # How long a result stays valid in the session
    RESULT_TTL_SECONDS = 30 * 60

    # Rate limiting (in-memory; suitable for a single-process demo server)
    RATELIMIT_ENABLED = _env_bool("RATELIMIT_ENABLED", True)
    RATELIMIT_STORAGE_URI = "memory://"
    RATELIMIT_HEADERS_ENABLED = True
    ANALYZE_RATE_LIMIT = _env_str("ANALYZE_RATE_LIMIT", "30 per minute")

    LOG_LEVEL = _env_str("LOG_LEVEL", "INFO").upper()
    HOST = _env_str("HOST", "127.0.0.1")
    PORT = _env_number("PORT", 5050, int)
    DEBUG = _env_bool("FLASK_DEBUG", False)

    # Confidence policy. It changes how a result is *presented*; probabilities are never altered.
    # Below MODEL_CONFIDENCE_THRESHOLD a result is shown as low confidence; below
    # MODEL_ABSTENTION_THRESHOLD no single condition is presented as the model's match.
    # Neither value has been clinically calibrated.
    MODEL_CONFIDENCE_THRESHOLD = _env_fraction("MODEL_CONFIDENCE_THRESHOLD", 0.95)
    MODEL_ABSTENTION_THRESHOLD = _env_fraction("MODEL_ABSTENTION_THRESHOLD", 0.50)

    # Optional OpenAI assistance. Off unless OPENAI_ENABLED=true AND a key is configured; even
    # then nothing is sent until a visitor gives consent on the Analyze page.
    OPENAI_ENABLED = _env_bool("OPENAI_ENABLED", False)
    OPENAI_API_KEY = _env_str("OPENAI_API_KEY")
    OPENAI_MODEL = _env_str("OPENAI_MODEL", "gpt-5.4-mini")
    OPENAI_REASONING_EFFORT = _env_str("OPENAI_REASONING_EFFORT")  # reasoning models only; empty = model default
    OPENAI_TIMEOUT_SECONDS = max(2.0, _env_number("OPENAI_TIMEOUT_SECONDS", 20.0))
    OPENAI_MAX_RETRIES = min(3, max(0, _env_number("OPENAI_MAX_RETRIES", 1, int)))
    OPENAI_MAX_OUTPUT_TOKENS = min(4000, max(256, _env_number("OPENAI_MAX_OUTPUT_TOKENS", 900, int)))
    OPENAI_MAX_REQUESTS_PER_SESSION = max(1, _env_number("OPENAI_MAX_REQUESTS_PER_SESSION", 30, int))
    # USD per million tokens, used only to estimate cost in the evaluation report.
    # Defaults: OpenAI's published gpt-5.4-mini prices (checked Nov 2026); update them for another model.
    OPENAI_PRICE_INPUT_PER_1M = max(0.0, _env_number("OPENAI_PRICE_INPUT_PER_1M", 0.75))
    OPENAI_PRICE_CACHED_INPUT_PER_1M = max(0.0, _env_number("OPENAI_PRICE_CACHED_INPUT_PER_1M", 0.075))
    OPENAI_PRICE_OUTPUT_PER_1M = max(0.0, _env_number("OPENAI_PRICE_OUTPUT_PER_1M", 4.50))
    AI_RATE_LIMIT = _env_str("AI_RATE_LIMIT", "12 per minute")
    AI_STATE_TTL_SECONDS = 30 * 60
    AI_MAX_SESSIONS = 500
    AI_MAX_CHAT_TURNS = 8
    AI_MAX_CHAT_MESSAGE_LENGTH = 500
    AI_MAX_CLARIFICATIONS = 3
    # Plain-language rewording of dataset descriptions, diet, precautions and lifestyle tips.
    # Off by default: enable it after a qualified person has reviewed the dataset content.
    AI_SIMPLIFY_DATASET = _env_bool("AI_SIMPLIFY_DATASET", False)
    AI_KNOWLEDGE_REVIEWED = _env_bool("AI_KNOWLEDGE_REVIEWED", False)


class TestingConfig(Config):
    TESTING = True
    SECRET_KEY = "test-secret-key-not-for-production"
    WTF_CSRF_ENABLED = False
    RATELIMIT_ENABLED = False
    # Tests never read the real key from .env; AI tests opt in with a fake gateway.
    OPENAI_ENABLED = False
    OPENAI_API_KEY = ""
    AI_SIMPLIFY_DATASET = False
