"""AI-assisted scene and atmosphere interpretation for ScoArt (Stage 5)."""

from __future__ import annotations

import base64
import io
import json
from typing import Any

import numpy as np
from PIL import Image

from ai_analysis import call_openai_json, get_openai_model, is_api_configured

VALID_INSTRUMENTS = {
    "piano",
    "violin",
    "cello",
    "flute",
    "clarinet",
    "guitar",
    "bass",
    "drums",
    "drums_soft",
    "synth",
    "pad",
}


def _encode_image_to_data_url(image_rgb: np.ndarray, max_dim: int = 512) -> str:
    """Encode an RGB array as a compact base64 JPEG data URL for GPT Vision."""
    img = Image.fromarray(image_rgb.astype(np.uint8))
    w, h = img.size
    if max(w, h) > max_dim:
        scale = max_dim / float(max(w, h))
        img = img.resize(
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            Image.Resampling.LANCZOS,
        )
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _fallback_scene_analysis(
    image_features: dict[str, Any],
    reason: str,
) -> dict[str, Any]:
    """Build a deterministic rule-based scene summary when OpenAI API is unavailable."""
    brightness = float(image_features.get("brightness", {}).get("mean_brightness", 0.5))
    saturation = float(image_features.get("brightness", {}).get("mean_saturation", 0.5))
    warm_cool = image_features.get("color", {}).get("warm_cool_ratio", {})
    warm = float(warm_cool.get("warm", 0.33))
    cool = float(warm_cool.get("cool", 0.33))
    curve = float(image_features.get("shape", {}).get("curve_ratio", 0.5))

    tone = "明るく鮮やか" if (brightness > 0.6 and saturation > 0.5) else "穏やかで落ち着いた" if brightness >= 0.35 else "静かで陰影のある"
    palette_desc = "暖色中心" if warm > cool + 0.1 else "寒色中心" if cool > warm + 0.1 else "バランスの取れた色調"
    line_desc = "柔らかな曲線主体" if curve >= 0.55 else "直線的で構造的"

    return {
        "scene_summary": f"{tone}、{palette_desc}・{line_desc}のビジュアル（ルールベース推定）",
        "atmosphere": f"{tone}な空気感",
        "detected_motifs": [],
        "suggested_mood_axes": {
            "valence": round(max(-1.0, min(1.0, (brightness - 0.5) * 1.4 + (warm - cool) * 0.4)), 3),
            "arousal": round(max(-1.0, min(1.0, (saturation - 0.5) * 1.2)), 3),
            "tension": round(max(0.0, min(1.0, float(image_features.get("color", {}).get("color_contrast", 0.3)))), 3),
        },
        "suggested_instruments": [],
        "ai_used": False,
        "model": None,
        "fallback_reason": reason,
    }


def analyze_scene_with_ai(
    image_rgb: np.ndarray,
    image_features: dict[str, Any],
    model: str | None = None,
    api_key: str | None = None,
    client: Any | None = None,
) -> dict[str, Any]:
    """Interpret the visual scene and atmosphere using OpenAI Vision (with safe fallback)."""
    if client is None and not is_api_configured(api_key):
        return _fallback_scene_analysis(
            image_features,
            reason="OPENAI_API_KEY が未設定（または yourkey のまま）のためルールベース推定を使用しました。",
        )

    feature_digest = {
        "mean_brightness": image_features.get("brightness", {}).get("mean_brightness"),
        "mean_saturation": image_features.get("brightness", {}).get("mean_saturation"),
        "warm_cool_ratio": image_features.get("color", {}).get("warm_cool_ratio"),
        "dominant_colors": [
            c.get("hex") for c in image_features.get("color", {}).get("dominant_colors", [])[:4]
        ],
        "straight_line_ratio": image_features.get("shape", {}).get("straight_line_ratio"),
        "curve_ratio": image_features.get("shape", {}).get("curve_ratio"),
        "whitespace_ratio": image_features.get("composition", {}).get("whitespace_ratio"),
    }

    system_prompt = (
        "You are ScoArt's visual scene interpreter. Analyze the artwork/photo together with its "
        "objective Stage-1 image metrics. Return ONLY a JSON object with keys: "
        '"scene_summary" (concise Japanese description of what is depicted), '
        '"atmosphere" (Japanese phrase describing mood/temperature), '
        '"detected_motifs" (list of 2-5 short Japanese motif nouns), '
        '"suggested_mood_axes" (object with floats valence [-1,1], arousal [-1,1], tension [0,1]), '
        '"suggested_instruments" (list of 2-4 instrument names chosen strictly from '
        '["piano","violin","cello","flute","clarinet","guitar","bass","drums","drums_soft","synth","pad"]).'
    )

    try:
        data_url = _encode_image_to_data_url(image_rgb)
        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"Objective Stage-1 image metrics:\n{json.dumps(feature_digest, ensure_ascii=False)}",
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": data_url},
                    },
                ],
            },
        ]
        raw = call_openai_json(
            messages=messages,
            model=model,
            api_key=api_key,
            client=client,
            temperature=0.4,
        )
        axes = raw.get("suggested_mood_axes", {})
        insts = [
            str(i).strip().lower()
            for i in raw.get("suggested_instruments", [])
            if str(i).strip().lower() in VALID_INSTRUMENTS
        ]
        motifs = [str(m).strip() for m in raw.get("detected_motifs", []) if str(m).strip()][:5]

        return {
            "scene_summary": str(raw.get("scene_summary", "")).strip() or "画像情景をAIで解釈しました",
            "atmosphere": str(raw.get("atmosphere", "")).strip() or "自然な空気感",
            "detected_motifs": motifs,
            "suggested_mood_axes": {
                "valence": round(max(-1.0, min(1.0, float(axes.get("valence", 0.0)))), 3),
                "arousal": round(max(-1.0, min(1.0, float(axes.get("arousal", 0.0)))), 3),
                "tension": round(max(0.0, min(1.0, float(axes.get("tension", 0.3)))), 3),
            },
            "suggested_instruments": insts[:4],
            "ai_used": True,
            "model": get_openai_model(model),
            "fallback_reason": None,
        }
    except Exception as exc:
        return _fallback_scene_analysis(
            image_features,
            reason=f"OpenAI シーン解析でエラーが発生したためフォールバックしました: {exc}",
        )
