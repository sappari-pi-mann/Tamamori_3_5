"""AI-assisted music parameter refinement for ScoArt (Stage 5).

Enhances Stage 2 rule-based music parameters using scene and emotion insights
without replacing the core algorithmic pipeline, and records a clear before/after diff.
"""

from __future__ import annotations

import copy
import json
from typing import Any

from ai_analysis import call_openai_json, get_openai_model, is_api_configured
from ai_analysis.scene_analysis import VALID_INSTRUMENTS
from music_parameters.mapping_config import (
    DEFAULT_CHORD_PROGRESSIONS,
    DEFAULT_CONFIG,
    DEFAULT_SCALE_CATALOG,
    MappingConfig,
)

VALID_CONTOURS = {"ascending", "descending", "arch", "wave", "leaping"}
VALID_ARTICULATIONS = {
    "legato": 0.92,
    "staccato": 0.50,
    "marcato": 0.65,
    "tenuto": 0.95,
    "portato": 0.78,
}


def compute_parameter_diff(
    before: dict[str, Any],
    after: dict[str, Any],
) -> list[dict[str, str]]:
    """Compute human-readable differences between rule-based and AI-assisted parameters."""
    checks = [
        ("BPM", str(before.get("BPM")), str(after.get("BPM"))),
        ("Scale", str(before.get("Scale")), str(after.get("Scale"))),
        (
            "Chord Category",
            str(before.get("Chord", {}).get("category")),
            str(after.get("Chord", {}).get("category")),
        ),
        (
            "Melody Instrument",
            str(before.get("Instrument", {}).get("melody")),
            str(after.get("Instrument", {}).get("melody")),
        ),
        (
            "Harmony Instrument",
            str(before.get("Instrument", {}).get("harmony")),
            str(after.get("Instrument", {}).get("harmony")),
        ),
        (
            "Melody Contour",
            str(before.get("Melody", {}).get("contour")),
            str(after.get("Melody", {}).get("contour")),
        ),
        (
            "Dissonance Level",
            f"{float(before.get('Harmony', {}).get('dissonance_level', 0.0)):.2f}",
            f"{float(after.get('Harmony', {}).get('dissonance_level', 0.0)):.2f}",
        ),
        (
            "Articulation",
            str(before.get("Articulation", {}).get("style")),
            str(after.get("Articulation", {}).get("style")),
        ),
    ]

    diffs: list[dict[str, str]] = []
    for field, b_val, a_val in checks:
        if b_val != a_val:
            diffs.append({"parameter": field, "before": b_val, "after": a_val})
    return diffs


def _fallback_assistance(
    base_params: dict[str, Any],
    reason: str,
) -> dict[str, Any]:
    """Return rule-based base_params untouched when AI assistance is unavailable."""
    params = copy.deepcopy(base_params)
    params["ai_assistance"] = {
        "ai_used": False,
        "model": None,
        "rationale": "AI補助は未適用（ルールベースパラメータをそのまま使用）",
        "fallback_reason": reason,
        "changes": [],
    }
    return params


def assist_music_parameters_with_ai(
    base_params: dict[str, Any],
    image_features: dict[str, Any],
    scene_analysis: dict[str, Any],
    emotion_analysis: dict[str, Any],
    config: MappingConfig = DEFAULT_CONFIG,
    model: str | None = None,
    api_key: str | None = None,
    client: Any | None = None,
) -> dict[str, Any]:
    """Refine Stage 2 rule-based parameters within safe musical bounds via OpenAI GPT."""
    if client is None and not is_api_configured(api_key):
        return _fallback_assistance(
            base_params,
            reason="OPENAI_API_KEY が未設定（または yourkey のまま）のためルールベースパラメータを使用しました。",
        )

    request_payload = {
        "rule_based_parameters": {
            "BPM": base_params.get("BPM"),
            "Key": base_params.get("Key"),
            "Scale": base_params.get("Scale"),
            "Chord_category": base_params.get("Chord", {}).get("category"),
            "Instrument": base_params.get("Instrument"),
            "Melody_contour": base_params.get("Melody", {}).get("contour"),
            "Dissonance_level": base_params.get("Harmony", {}).get("dissonance_level"),
            "Articulation_style": base_params.get("Articulation", {}).get("style"),
        },
        "scene_analysis": {
            "scene_summary": scene_analysis.get("scene_summary"),
            "atmosphere": scene_analysis.get("atmosphere"),
            "detected_motifs": scene_analysis.get("detected_motifs"),
            "suggested_instruments": scene_analysis.get("suggested_instruments"),
        },
        "emotion_analysis": {
            "emotion_summary": emotion_analysis.get("emotion_summary"),
            "organized_emotions": emotion_analysis.get("organized_emotions"),
            "nuanced_valence": emotion_analysis.get("nuanced_valence"),
            "nuanced_arousal": emotion_analysis.get("nuanced_arousal"),
            "nuanced_tension": emotion_analysis.get("nuanced_tension"),
            "relationship": emotion_analysis.get("image_emotion_relationship"),
        },
        "image_summary": {
            "brightness": image_features.get("brightness", {}).get("mean_brightness"),
            "saturation": image_features.get("brightness", {}).get("mean_saturation"),
            "curve_ratio": image_features.get("shape", {}).get("curve_ratio"),
        },
        "allowed_scales": list(DEFAULT_SCALE_CATALOG.keys()),
        "allowed_chord_categories": list(DEFAULT_CHORD_PROGRESSIONS.keys()),
        "allowed_instruments": sorted(VALID_INSTRUMENTS - {"drums", "drums_soft", "pad", "bass"}),
        "allowed_contours": sorted(VALID_CONTOURS),
        "allowed_articulations": sorted(VALID_ARTICULATIONS.keys()),
    }

    system_prompt = (
        "You are ScoArt's musical parameter advisor. Refine the existing rule-based parameters "
        "to better reflect the scene's imagery and the user's nuanced emotions, without discarding "
        "either side. Return ONLY a JSON object with keys: "
        '"bpm_delta" (integer in [-18, 18]), '
        '"scale" (one of allowed_scales or null to keep), '
        '"chord_category" (one of allowed_chord_categories or null to keep), '
        '"melody_instrument" (one of allowed_instruments or null to keep), '
        '"harmony_instrument" (one of allowed_instruments or null to keep), '
        '"contour" (one of allowed_contours or null to keep), '
        '"dissonance_delta" (float in [-0.25, 0.25]), '
        '"articulation_style" (one of allowed_articulations or null to keep), '
        '"rationale" (concise Japanese explanation of why these musical adjustments fit the image and emotion).'
    )

    try:
        raw = call_openai_json(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(request_payload, ensure_ascii=False)},
            ],
            model=model,
            api_key=api_key,
            client=client,
            temperature=0.35,
        )

        refined = copy.deepcopy(base_params)

        # Bounded BPM adjustment
        bpm_delta = max(-18, min(18, int(round(float(raw.get("bpm_delta", 0) or 0)))))
        refined["BPM"] = max(config.min_bpm, min(config.max_bpm, int(base_params["BPM"]) + bpm_delta))

        # Scale refinement
        new_scale = raw.get("scale")
        if isinstance(new_scale, str) and new_scale in DEFAULT_SCALE_CATALOG:
            refined["Scale"] = new_scale
            refined["scale_intervals"] = list(DEFAULT_SCALE_CATALOG[new_scale])

        # Chord category refinement
        new_cat = raw.get("chord_category")
        if isinstance(new_cat, str) and new_cat in DEFAULT_CHORD_PROGRESSIONS:
            refined["Chord"]["category"] = new_cat
            refined["Chord"]["progression"] = list(DEFAULT_CHORD_PROGRESSIONS[new_cat][0])

        # Instrument refinement (preserve distinct melody vs harmony)
        mel_inst = raw.get("melody_instrument")
        if isinstance(mel_inst, str) and mel_inst in VALID_INSTRUMENTS and mel_inst not in {"drums", "drums_soft", "pad"}:
            refined["Instrument"]["melody"] = mel_inst

        harm_inst = raw.get("harmony_instrument")
        if isinstance(harm_inst, str) and harm_inst in VALID_INSTRUMENTS and harm_inst not in {"drums", "drums_soft", "pad"}:
            if harm_inst != refined["Instrument"]["melody"]:
                refined["Instrument"]["harmony"] = harm_inst

        # Rebuild ensemble list cleanly
        inst_map = refined["Instrument"]
        ensemble = [
            inst_map[r]
            for r in ("melody", "harmony", "bass", "rhythm", "pad")
            if inst_map.get(r) and inst_map.get(r) != "none"
        ]
        inst_map["ensemble"] = list(dict.fromkeys(ensemble))

        # Contour refinement
        new_contour = raw.get("contour")
        if isinstance(new_contour, str) and new_contour in VALID_CONTOURS:
            refined["Melody"]["contour"] = new_contour

        # Bounded dissonance adjustment
        diss_delta = max(-0.25, min(0.25, float(raw.get("dissonance_delta", 0.0) or 0.0)))
        new_diss = round(max(0.0, min(1.0, float(base_params["Harmony"]["dissonance_level"]) + diss_delta)), 4)
        refined["Harmony"]["dissonance_level"] = new_diss
        refined["Harmony"]["stability"] = round(1.0 - new_diss, 4)
        refined["Chord"]["dissonance_level"] = new_diss

        # Articulation refinement
        new_art = raw.get("articulation_style")
        if isinstance(new_art, str) and new_art in VALID_ARTICULATIONS:
            refined["Articulation"]["style"] = new_art
            refined["Articulation"]["note_length_ratio"] = VALID_ARTICULATIONS[new_art]

        changes = compute_parameter_diff(base_params, refined)
        refined["ai_assistance"] = {
            "ai_used": True,
            "model": get_openai_model(model),
            "rationale": str(raw.get("rationale", "")).strip() or "情景と感情のニュアンスを踏まえて音楽パラメータを微調整しました。",
            "fallback_reason": None,
            "changes": changes,
        }
        return refined
    except Exception as exc:
        return _fallback_assistance(
            base_params,
            reason=f"OpenAI パラメータ補助でエラーが発生したためフォールバックしました: {exc}",
        )
