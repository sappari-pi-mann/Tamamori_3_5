"""AI-assisted user emotion & free-text interpretation for ScoArt (Stage 5)."""

from __future__ import annotations

import json
from typing import Any

from ai_analysis import call_openai_json, get_openai_model, is_api_configured
from music_parameters.emotion_input import EmotionState
from music_parameters.mapping_config import STANDARD_EMOTIONS


def _fallback_emotion_analysis(
    emotion_state: EmotionState,
    reason: str,
) -> dict[str, Any]:
    """Build deterministic fallback from Stage 2 rule-based EmotionState."""
    if emotion_state.emotions:
        summary = " / ".join(f"{k}({v*100:.0f}%)" for k, v in emotion_state.emotions.items())
    elif emotion_state.free_text.strip():
        summary = "自由入力から直接の感情キーワードが検出されなかったため中立として扱いました"
    else:
        summary = "感情未入力（画像特徴をベースに構成）"

    return {
        "emotion_summary": summary,
        "organized_emotions": dict(emotion_state.emotions),
        "nuanced_valence": emotion_state.valence,
        "nuanced_arousal": emotion_state.arousal,
        "nuanced_tension": emotion_state.tension,
        "image_emotion_relationship": "harmonious",
        "ai_used": False,
        "model": None,
        "fallback_reason": reason,
    }


def analyze_emotion_with_ai(
    emotion_state: EmotionState,
    scene_analysis: dict[str, Any] | None = None,
    model: str | None = None,
    api_key: str | None = None,
    client: Any | None = None,
) -> dict[str, Any]:
    """Interpret nuanced free-text and mixed emotions via OpenAI GPT (with fallback)."""
    has_user_input = bool(emotion_state.emotions) or bool(emotion_state.free_text.strip())
    if not has_user_input:
        return _fallback_emotion_analysis(
            emotion_state,
            reason="ユーザー感情の入力がないためAI感情解析をスキップしました。",
        )

    if client is None and not is_api_configured(api_key):
        return _fallback_emotion_analysis(
            emotion_state,
            reason="OPENAI_API_KEY が未設定（または yourkey のまま）のためルールベース感情解析を使用しました。",
        )

    payload = {
        "selected_emotions": emotion_state.emotions,
        "free_text": emotion_state.free_text,
        "rule_based_axes": {
            "valence": emotion_state.valence,
            "arousal": emotion_state.arousal,
            "tension": emotion_state.tension,
        },
        "scene_context": {
            "scene_summary": (scene_analysis or {}).get("scene_summary", ""),
            "atmosphere": (scene_analysis or {}).get("atmosphere", ""),
        },
        "allowed_emotion_labels": list(STANDARD_EMOTIONS),
    }

    system_prompt = (
        "You are ScoArt's emotion interpreter. Organize the user's selected emotions and free-form text "
        "without erasing subtle contradictions (e.g., bittersweetness or feeling sad while looking at a bright image). "
        "Return ONLY a JSON object with keys: "
        '"emotion_summary" (concise Japanese summary of the user\'s emotional state), '
        '"organized_emotions" (object mapping labels from allowed_emotion_labels to normalized weights summing to 1.0), '
        '"nuanced_valence" (float in [-1, 1]), '
        '"nuanced_arousal" (float in [-1, 1]), '
        '"nuanced_tension" (float in [0, 1]), '
        '"image_emotion_relationship" (one of "harmonious", "contrasting", "bittersweet", "amplifying").'
    )

    try:
        raw = call_openai_json(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            model=model,
            api_key=api_key,
            client=client,
            temperature=0.3,
        )

        raw_emos = raw.get("organized_emotions", {})
        cleaned_emos: dict[str, float] = {}
        if isinstance(raw_emos, dict):
            for k, v in raw_emos.items():
                if k in STANDARD_EMOTIONS:
                    w = max(0.0, float(v))
                    if w > 0.0:
                        cleaned_emos[k] = w
        if cleaned_emos:
            total = sum(cleaned_emos.values())
            cleaned_emos = {k: round(v / total, 4) for k, v in cleaned_emos.items()}
        else:
            cleaned_emos = dict(emotion_state.emotions)

        rel = str(raw.get("image_emotion_relationship", "harmonious")).strip().lower()
        if rel not in {"harmonious", "contrasting", "bittersweet", "amplifying"}:
            rel = "harmonious"

        return {
            "emotion_summary": str(raw.get("emotion_summary", "")).strip() or "ユーザーの感情を整理しました",
            "organized_emotions": cleaned_emos,
            "nuanced_valence": round(max(-1.0, min(1.0, float(raw.get("nuanced_valence", emotion_state.valence)))), 4),
            "nuanced_arousal": round(max(-1.0, min(1.0, float(raw.get("nuanced_arousal", emotion_state.arousal)))), 4),
            "nuanced_tension": round(max(0.0, min(1.0, float(raw.get("nuanced_tension", emotion_state.tension)))), 4),
            "image_emotion_relationship": rel,
            "ai_used": True,
            "model": get_openai_model(model),
            "fallback_reason": None,
        }
    except Exception as exc:
        return _fallback_emotion_analysis(
            emotion_state,
            reason=f"OpenAI 感情解析でエラーが発生したためフォールバックしました: {exc}",
        )
