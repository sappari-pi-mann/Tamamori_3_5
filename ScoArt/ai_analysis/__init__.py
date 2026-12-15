"""ScoArt Stage 5: OpenAI API (GPT) assistance package.

Provides scene interpretation, emotion organization, and bounded music
parameter assistance while preserving safe rule-based fallbacks when no API
key is configured or an API error occurs.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from dotenv import dotenv_values, load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"

PLACEHOLDER_KEYS = {
    "",
    "yourkey",
    "your_key",
    "your_api_key",
    "your-openai-api-key",
    "changeme",
    "sk-yourkey",
}

DEFAULT_OPENAI_MODEL = "gpt-4o-mini"


def _load_env_values() -> dict[str, str]:
    if ENV_PATH.is_file():
        load_dotenv(dotenv_path=ENV_PATH, override=False)
        return {k: (v or "").strip() for k, v in dotenv_values(ENV_PATH).items()}
    return {}


def get_openai_api_key(api_key: str | None = None) -> str:
    """Resolve OpenAI API key from argument, environment variable, or .env."""
    if api_key is not None:
        return api_key.strip()

    env_vals = _load_env_values()
    env_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if env_key and env_key.lower() not in PLACEHOLDER_KEYS:
        return env_key

    file_key = env_vals.get("OPENAI_API_KEY", "").strip()
    if file_key and file_key.lower() not in PLACEHOLDER_KEYS:
        return file_key

    return env_key or file_key


def get_openai_model(model: str | None = None) -> str:
    """Resolve OpenAI model name from argument, environment variable, or .env."""
    if model is not None and model.strip():
        return model.strip()
    env_vals = _load_env_values()
    return (
        os.environ.get("OPENAI_MODEL", "").strip()
        or env_vals.get("OPENAI_MODEL", "").strip()
        or DEFAULT_OPENAI_MODEL
    )


def is_api_configured(api_key: str | None = None) -> bool:
    """Return True when a non-placeholder OpenAI API key is available."""
    resolved = get_openai_api_key(api_key)
    return bool(resolved) and resolved.lower() not in PLACEHOLDER_KEYS


def create_openai_client(api_key: str | None = None, timeout: float = 25.0) -> Any:
    """Instantiate an OpenAI client using the configured API key."""
    from openai import OpenAI

    resolved = get_openai_api_key(api_key)
    return OpenAI(api_key=resolved, timeout=timeout)


def call_openai_json(
    messages: list[dict[str, Any]],
    model: str | None = None,
    api_key: str | None = None,
    client: Any | None = None,
    temperature: float = 0.4,
) -> dict[str, Any]:
    """Call OpenAI Chat Completions in JSON mode and parse the response dict."""
    active_client = client if client is not None else create_openai_client(api_key=api_key)
    resolved_model = get_openai_model(model)
    response = active_client.chat.completions.create(
        model=resolved_model,
        messages=messages,
        response_format={"type": "json_object"},
        temperature=temperature,
    )
    content = response.choices[0].message.content or "{}"
    parsed = json.loads(content)
    if not isinstance(parsed, dict):
        raise ValueError("OpenAI JSON response was not an object")
    return parsed


from ai_analysis.emotion_analysis import analyze_emotion_with_ai  # noqa: E402
from ai_analysis.music_parameter_assistance import assist_music_parameters_with_ai  # noqa: E402
from ai_analysis.scene_analysis import analyze_scene_with_ai  # noqa: E402

__all__ = [
    "analyze_emotion_with_ai",
    "analyze_scene_with_ai",
    "assist_music_parameters_with_ai",
    "call_openai_json",
    "create_openai_client",
    "get_openai_api_key",
    "get_openai_model",
    "is_api_configured",
]
