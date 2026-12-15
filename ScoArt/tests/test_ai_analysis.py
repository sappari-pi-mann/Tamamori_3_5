"""Verification tests for ScoArt Stage 5 (ai_analysis + fallback + comparison)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from streamlit.testing.v1 import AppTest

from ai_analysis import (
    analyze_emotion_with_ai,
    analyze_scene_with_ai,
    assist_music_parameters_with_ai,
    is_api_configured,
)
from image_analysis import extract_features_from_array
from music_parameters import (
    DEFAULT_CONFIG,
    map_features_to_music_parameters,
    map_features_with_ai_assistance,
    parse_emotion_input,
)


def _sample_image_rgb() -> np.ndarray:
    img = np.zeros((120, 120, 3), dtype=np.uint8)
    img[:, :] = (235, 175, 95)
    return img


class _FakeCompletions:
    def __init__(self, payloads: list[dict[str, Any] | Exception]) -> None:
        self._payloads = list(payloads)
        self._idx = 0

    def create(self, **kwargs: Any) -> Any:
        item = self._payloads[min(self._idx, len(self._payloads) - 1)]
        self._idx += 1
        if isinstance(item, Exception):
            raise item
        msg = SimpleNamespace(content=json.dumps(item, ensure_ascii=False))
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


class _FakeOpenAIClient:
    def __init__(self, payloads: list[dict[str, Any] | Exception]) -> None:
        self.chat = SimpleNamespace(completions=_FakeCompletions(payloads))


def test_placeholder_key_triggers_safe_fallback(monkeypatch: Any) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "yourkey")
    assert is_api_configured() is False

    img = _sample_image_rgb()
    features = extract_features_from_array(img)
    bundle = map_features_with_ai_assistance(
        image_features=features,
        image_rgb=img,
        emotions="懐かしい",
        free_text="夕焼けを見て切ない気持ち",
        use_ai=True,
        api_key="yourkey",
    )

    assert bundle["ai_enabled"] is True
    assert bundle["ai_active"] is False
    assert bundle["final_params"] == bundle["rule_based_params"]
    assert bundle["comparison_changes"] == []
    assert len(bundle["fallback_notices"]) >= 1


def test_api_error_triggers_safe_fallback() -> None:
    img = _sample_image_rgb()
    features = extract_features_from_array(img)
    emo_state = parse_emotion_input(emotions="悲しい")
    base_params = map_features_to_music_parameters(features, emotions=emo_state)

    failing_client = _FakeOpenAIClient([RuntimeError("Simulated API outage")])

    scene_res = analyze_scene_with_ai(img, features, client=failing_client)
    emo_res = analyze_emotion_with_ai(emo_state, scene_analysis=scene_res, client=failing_client)
    assist_res = assist_music_parameters_with_ai(
        base_params, features, scene_res, emo_res, config=DEFAULT_CONFIG, client=failing_client
    )

    assert scene_res["ai_used"] is False
    assert emo_res["ai_used"] is False
    assert assist_res["ai_assistance"]["ai_used"] is False
    assert assist_res["BPM"] == base_params["BPM"]


def test_ai_assistance_refines_parameters_and_records_comparison() -> None:
    img = _sample_image_rgb()
    features = extract_features_from_array(img)

    fake_client = _FakeOpenAIClient(
        [
            # 1. Scene analysis response
            {
                "scene_summary": "夕暮れの穏やかな海辺の情景",
                "atmosphere": "温かくも少し物悲しい余韻",
                "detected_motifs": ["夕日", "海", "水平線"],
                "suggested_mood_axes": {"valence": 0.1, "arousal": -0.3, "tension": 0.45},
                "suggested_instruments": ["piano", "flute", "pad"],
            },
            # 2. Emotion analysis response
            {
                "emotion_summary": "懐かしさの中に切なさが混じる感情",
                "organized_emotions": {"懐かしい": 0.6, "寂しい": 0.4},
                "nuanced_valence": -0.15,
                "nuanced_arousal": -0.35,
                "nuanced_tension": 0.45,
                "image_emotion_relationship": "bittersweet",
            },
            # 3. Music parameter assistance response
            {
                "bpm_delta": -8,
                "scale": "dorian",
                "chord_category": "bittersweet_divergent",
                "melody_instrument": "flute",
                "harmony_instrument": "piano",
                "contour": "arch",
                "dissonance_delta": 0.12,
                "articulation_style": "legato",
                "rationale": "夕暮れの海辺の情景と切ない余韻に合わせ、ドリア旋法とフルートで温かく切ない響きへ調整しました。",
            },
        ]
    )

    bundle = map_features_with_ai_assistance(
        image_features=features,
        image_rgb=img,
        free_text="夕暮れを見て胸が少し締め付けられる",
        use_ai=True,
        client=fake_client,
    )

    assert bundle["ai_active"] is True
    assert bundle["scene_analysis"]["ai_used"] is True
    assert bundle["emotion_analysis"]["ai_used"] is True
    assert bundle["final_params"]["ai_assistance"]["ai_used"] is True
    assert bundle["final_params"]["Scale"] == "dorian"
    assert bundle["final_params"]["Instrument"]["melody"] == "flute"
    assert len(bundle["comparison_changes"]) >= 1
    assert "ドリア旋法" in bundle["final_params"]["ai_assistance"]["rationale"]


def test_streamlit_app_renders_stage5_ui() -> None:
    app_path = Path(__file__).resolve().parent.parent / "web" / "app.py"
    at = AppTest.from_file(str(app_path)).run(timeout=15)
    assert not at.exception
