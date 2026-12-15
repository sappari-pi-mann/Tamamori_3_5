"""Image-to-music parameter mapping module for ScoArt (Stage 2).

Combines objective image features (Stage 1) with user emotion input (Stage 2)
using configurable weights from mapping_config.py. No AI API is used.
"""

from __future__ import annotations

from typing import Any

from music_parameters.emotion_input import EmotionState, parse_emotion_input
from music_parameters.mapping_config import (
    DEFAULT_CHORD_PROGRESSIONS,
    DEFAULT_CONFIG,
    DEFAULT_SCALE_CATALOG,
    KEYS_CIRCLE,
    MappingConfig,
)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _extract_image_axes(image_features: dict[str, Any], config: MappingConfig) -> dict[str, float]:
    """Derive multi-feature valence, arousal, and tension axes from Stage 1 features."""
    color = image_features.get("color", {})
    brightness = image_features.get("brightness", {})
    edge = image_features.get("edge", {})
    shape = image_features.get("shape", {})
    composition = image_features.get("composition", {})

    mean_bri = float(brightness.get("mean_brightness", 0.5))
    mean_sat = float(brightness.get("mean_saturation", 0.5))
    rms_contrast = float(brightness.get("rms_contrast", 0.2))
    color_contrast = float(color.get("color_contrast", 0.3))
    warm_cool = color.get("warm_cool_ratio", {})
    warm = float(warm_cool.get("warm", 0.33))
    cool = float(warm_cool.get("cool", 0.33))
    warm_cool_diff = _clamp(warm - cool, -1.0, 1.0)

    visual_density = float(composition.get("visual_density", 0.3))
    lr_bal = float(composition.get("left_right_balance", {}).get("balance_score", 0.8))
    tb_bal = float(composition.get("top_bottom_balance", {}).get("balance_score", 0.8))
    balance_score = 0.5 * (lr_bal + tb_bal)
    imbalance = 1.0 - balance_score

    edge_density = float(edge.get("edge_density", 0.05))
    edge_strength = float(edge.get("edge_strength_mean", 0.15))

    line_regularity = float(shape.get("line_regularity", 0.5))
    line_irregularity = 1.0 - line_regularity
    line_intersection = float(shape.get("line_intersection_ratio", 0.1))
    straight_ratio = float(shape.get("straight_line_ratio", 0.5))
    curve_ratio = float(shape.get("curve_ratio", 0.5))

    # Image valence in [-1, 1]
    vw = config.image_valence_subweights
    raw_val = (
        vw.get("brightness", 0.4) * (mean_bri * 2.0 - 1.0)
        + vw.get("warm_cool_diff", 0.25) * warm_cool_diff
        + vw.get("saturation", 0.2) * (mean_sat * 2.0 - 1.0) * 0.6
        + vw.get("balance_score", 0.15) * (balance_score * 2.0 - 1.0) * 0.5
    )
    image_valence = _clamp(raw_val, -1.0, 1.0)

    # Image arousal in [-1, 1]
    aw = config.image_arousal_subweights
    norm_edge_density = _clamp(edge_density * 6.0, 0.0, 1.0)
    norm_rms = _clamp(rms_contrast * 3.0, 0.0, 1.0)
    raw_aro = (
        aw.get("visual_density", 0.3) * (visual_density * 2.0 - 1.0)
        + aw.get("edge_density", 0.25) * (norm_edge_density * 2.0 - 1.0)
        + aw.get("saturation", 0.2) * (mean_sat * 2.0 - 1.0)
        + aw.get("rms_contrast", 0.15) * (norm_rms * 2.0 - 1.0)
        + aw.get("line_intersection", 0.1) * (line_intersection * 2.0 - 1.0)
    )
    image_arousal = _clamp(raw_aro, -1.0, 1.0)

    # Image tension in [0, 1]
    tw = config.image_tension_subweights
    raw_ten = (
        tw.get("line_irregularity", 0.3) * line_irregularity
        + tw.get("color_contrast", 0.25) * color_contrast
        + tw.get("edge_strength", 0.25) * _clamp(edge_strength * 3.0, 0.0, 1.0)
        + tw.get("imbalance", 0.2) * imbalance
    )
    image_tension = _clamp(raw_ten, 0.0, 1.0)

    return {
        "image_valence": round(image_valence, 4),
        "image_arousal": round(image_arousal, 4),
        "image_tension": round(image_tension, 4),
        "mean_brightness": mean_bri,
        "mean_saturation": mean_sat,
        "visual_density": visual_density,
        "edge_density": norm_edge_density,
        "line_intersection": line_intersection,
        "straight_ratio": straight_ratio,
        "curve_ratio": curve_ratio,
        "line_regularity": line_regularity,
        "whitespace_ratio": float(composition.get("whitespace_ratio", 0.3)),
        "hue_deg": float(color.get("hue_circular_mean_deg", 0.0)),
        "warm_cool_diff": warm_cool_diff,
        "balance_score": balance_score,
    }


def _select_key(hue_deg: float, combined_valence: float) -> str:
    """Select a musical key from hue and combined valence."""
    hue_idx = int((hue_deg % 360.0) / 30.0) % len(KEYS_CIRCLE)
    # Shift slightly toward flat/warm keys when valence is lower
    if combined_valence < -0.2:
        hue_idx = (hue_idx + 2) % len(KEYS_CIRCLE)
    return KEYS_CIRCLE[hue_idx]


def _select_scale(
    combined_valence: float,
    combined_tension: float,
    is_divergent: bool,
    warm_cool_diff: float,
) -> str:
    """Select scale considering valence, tension, and image-emotion divergence."""
    if is_divergent:
        if combined_valence >= 0.0:
            return "lydian" if warm_cool_diff >= 0 else "mixolydian"
        return "dorian"

    if combined_valence >= 0.35:
        return "lydian" if combined_tension > 0.45 else "major"
    if combined_valence >= 0.05:
        return "mixolydian" if combined_tension > 0.4 else "pentatonic_major"
    if combined_valence >= -0.35:
        return "dorian" if warm_cool_diff >= 0 else "natural_minor"
    return "harmonic_minor" if combined_tension >= 0.65 else "natural_minor"


def _select_chord_progression(
    combined_valence: float,
    combined_tension: float,
    is_divergent: bool,
    hue_deg: float,
) -> dict[str, Any]:
    """Select a chord progression category and concrete Roman-numeral progression."""
    if is_divergent:
        category = "bittersweet_divergent"
    elif combined_tension >= 0.68:
        category = "tense_dramatic"
    elif combined_valence >= 0.40:
        category = "bright_stable"
    elif combined_valence >= 0.0:
        category = "warm_nostalgic"
    else:
        category = "calm_melancholic"

    options = DEFAULT_CHORD_PROGRESSIONS[category]
    idx = int(hue_deg // 120.0) % len(options)
    return {
        "category": category,
        "progression": list(options[idx]),
        "harmonic_rhythm_bars": 2 if combined_tension < 0.4 and combined_valence > -0.2 else 1,
        "dissonance_level": round(_clamp(combined_tension, 0.0, 1.0), 4),
    }


def _select_instruments(
    axes: dict[str, float],
    emotion_state: EmotionState,
    combined_valence: float,
    combined_arousal: float,
    combined_tension: float,
    is_divergent: bool,
) -> dict[str, Any]:
    """Assign distinct instruments to musical roles based on image and emotion traits."""
    curve_ratio = axes["curve_ratio"]
    straight_ratio = axes["straight_ratio"]
    warm_cool_diff = axes["warm_cool_diff"]

    # Melody instrument
    if is_divergent:
        melody = "violin" if curve_ratio >= 0.5 else "piano"
    elif combined_arousal > 0.35 and straight_ratio > 0.55:
        melody = "synth" if axes["mean_saturation"] > 0.55 else "piano"
    elif warm_cool_diff < -0.15 and combined_arousal < 0.2:
        melody = "flute"
    elif combined_valence < -0.3 and curve_ratio > 0.5:
        melody = "cello" if combined_arousal < -0.2 else "violin"
    elif curve_ratio > 0.55:
        melody = "clarinet" if warm_cool_diff >= 0 else "flute"
    else:
        melody = "piano"

    # Harmony instrument (avoid duplicating melody)
    if melody in ("violin", "cello", "flute", "clarinet"):
        harmony = "piano" if straight_ratio >= 0.35 else "guitar"
    elif melody == "synth":
        harmony = "piano"
    else:
        harmony = "guitar" if warm_cool_diff > 0.1 else "violin"

    # Bass instrument
    bass = "cello" if (combined_arousal < 0.0 and curve_ratio > 0.5) else "bass"

    # Rhythm instrument
    if combined_arousal > 0.15 or combined_tension > 0.55:
        rhythm = "drums"
    else:
        rhythm = "drums_soft" if emotion_state.arousal > -0.3 else "none"

    # Background pad
    pad = "pad"

    ensemble = [inst for inst in (melody, harmony, bass, rhythm, pad) if inst != "none"]
    # Preserve order while ensuring uniqueness in ensemble list
    unique_ensemble = list(dict.fromkeys(ensemble))

    return {
        "melody": melody,
        "harmony": harmony,
        "bass": bass,
        "rhythm": rhythm,
        "pad": pad,
        "ensemble": unique_ensemble,
    }


def map_features_to_music_parameters(
    image_features: dict[str, Any],
    emotions: str | list[str] | dict[str, float] | EmotionState | None = None,
    free_text: str = "",
    config: MappingConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    """Convert Stage 1 image features and user emotions into Stage 2 music parameters.

    Args:
        image_features: Output dictionary from Stage 1 extract_features().
        emotions: Optional user emotion selection(s) or pre-parsed EmotionState.
        free_text: Optional free-form emotion text.
        config: MappingConfig containing tunable weights and rules.

    Returns:
        Dictionary containing BPM, Key, Scale, Chord, Rhythm, Melody, Harmony,
        Instrument, Dynamics, Articulation, Duration, and analysis_summary.
    """
    if isinstance(emotions, EmotionState):
        emotion_state = emotions
    else:
        emotion_state = parse_emotion_input(emotions=emotions, free_text=free_text, config=config)

    axes = _extract_image_axes(image_features, config=config)

    # Combine image & emotion axes
    if emotion_state.intensity > 0.0:
        w_img_v = config.image_valence_weight
        w_emo_v = config.emotion_valence_weight
        v_norm = max(1e-6, w_img_v + w_emo_v)
        combined_valence = _clamp(
            (w_img_v * axes["image_valence"] + w_emo_v * emotion_state.valence) / v_norm,
            -1.0,
            1.0,
        )

        w_img_a = config.image_arousal_weight
        w_emo_a = config.emotion_arousal_weight
        a_norm = max(1e-6, w_img_a + w_emo_a)
        combined_arousal = _clamp(
            (w_img_a * axes["image_arousal"] + w_emo_a * emotion_state.arousal) / a_norm,
            -1.0,
            1.0,
        )

        valence_diff = abs(axes["image_valence"] - emotion_state.valence)
        divergence = _clamp(valence_diff / 2.0, 0.0, 1.0)
        is_divergent = valence_diff >= config.divergence_threshold

        combined_tension = _clamp(
            config.image_tension_weight * axes["image_tension"]
            + config.emotion_tension_weight * emotion_state.tension
            + config.divergence_tension_weight * divergence,
            0.0,
            1.0,
        )
    else:
        combined_valence = axes["image_valence"]
        combined_arousal = axes["image_arousal"]
        divergence = 0.0
        is_divergent = False
        combined_tension = axes["image_tension"]

    # 1. BPM (multi-feature weighted calculation)
    bw = config.bpm_weights
    raw_bpm = (
        config.base_bpm
        + bw.get("emotion_arousal", 28.0) * (emotion_state.arousal if emotion_state.intensity > 0 else 0.0)
        + bw.get("visual_density", 14.0) * (axes["visual_density"] * 2.0 - 1.0)
        + bw.get("edge_density", 12.0) * (axes["edge_density"] * 2.0 - 1.0)
        + bw.get("saturation", 10.0) * (axes["mean_saturation"] * 2.0 - 1.0)
        + bw.get("brightness", 8.0) * (axes["mean_brightness"] * 2.0 - 1.0)
        + bw.get("line_intersection", 8.0) * (axes["line_intersection"] * 2.0 - 1.0)
        + bw.get("straight_vs_curve", 4.0) * (axes["straight_ratio"] - axes["curve_ratio"])
    )
    bpm = int(round(_clamp(raw_bpm, float(config.min_bpm), float(config.max_bpm))))

    # 2. Key & Scale
    key = _select_key(axes["hue_deg"], combined_valence)
    scale = _select_scale(combined_valence, combined_tension, is_divergent, axes["warm_cool_diff"])
    scale_intervals = list(DEFAULT_SCALE_CATALOG[scale])

    # 3. Chord
    chord = _select_chord_progression(combined_valence, combined_tension, is_divergent, axes["hue_deg"])

    # 4. Rhythm
    rhythm_density = _clamp(0.45 + 0.35 * combined_arousal + 0.15 * axes["visual_density"], 0.1, 1.0)
    syncopation = _clamp(0.15 + 0.55 * combined_tension + (0.15 if is_divergent else 0.0), 0.0, 1.0)
    if axes["curve_ratio"] > 0.65 and combined_arousal < 0.2:
        time_signature = "3/4" if axes["whitespace_ratio"] > 0.4 else "6/8"
        groove = "flowing"
    elif syncopation > 0.55 and axes["straight_ratio"] < 0.6:
        time_signature = "4/4"
        groove = "swing"
    else:
        time_signature = "4/4"
        groove = "straight"

    rhythm = {
        "time_signature": time_signature,
        "density": round(rhythm_density, 4),
        "syncopation": round(syncopation, 4),
        "groove": groove,
        "rest_ratio": round(_clamp(0.15 + 0.45 * axes["whitespace_ratio"], 0.05, 0.7), 4),
    }

    # 5. Melody
    register_center = int(round(60 + 10 * axes["mean_brightness"] + 4 * combined_valence))
    register_span = int(round(12 + 8 * (1.0 - axes["line_regularity"]) + 4 * abs(combined_arousal)))
    pitch_low = max(48, register_center - register_span // 2)
    pitch_high = min(88, register_center + register_span // 2)

    if is_divergent:
        contour = "arch"
    elif combined_valence >= 0.25 and combined_arousal >= 0.0:
        contour = "ascending"
    elif combined_valence <= -0.25:
        contour = "descending"
    elif combined_tension >= 0.65:
        contour = "leaping"
    else:
        contour = "wave"

    melody = {
        "pitch_range": [pitch_low, pitch_high],
        "contour": contour,
        "stepwise_ratio": round(_clamp(0.8 - 0.35 * combined_tension + 0.15 * axes["curve_ratio"], 0.2, 0.95), 4),
        "note_density": round(_clamp(0.4 + 0.4 * combined_arousal - 0.2 * axes["whitespace_ratio"], 0.15, 0.95), 4),
        "repetition": round(_clamp(0.35 + 0.45 * axes["line_regularity"], 0.15, 0.9), 4),
    }

    # 6. Harmony
    harmony = {
        "voicing_density": 4 if (is_divergent or combined_tension > 0.45) else 3,
        "dissonance_level": round(combined_tension, 4),
        "stability": round(_clamp(1.0 - combined_tension, 0.0, 1.0), 4),
        "modulation_tendency": round(_clamp(0.1 + 0.5 * divergence + 0.3 * combined_tension, 0.0, 1.0), 4),
    }

    # 7. Instrument
    instrument = _select_instruments(
        axes=axes,
        emotion_state=emotion_state,
        combined_valence=combined_valence,
        combined_arousal=combined_arousal,
        combined_tension=combined_tension,
        is_divergent=is_divergent,
    )

    # 8. Dynamics
    velocity_mean = int(round(_clamp(72 + 24 * combined_arousal + 10 * axes["mean_saturation"], 42, 114)))
    if velocity_mean >= 100:
        base_level = "ff"
    elif velocity_mean >= 86:
        base_level = "f"
    elif velocity_mean >= 72:
        base_level = "mf"
    elif velocity_mean >= 58:
        base_level = "mp"
    else:
        base_level = "p"

    dynamics = {
        "base_level": base_level,
        "velocity_mean": velocity_mean,
        "dynamic_range": round(_clamp(0.25 + 0.5 * combined_tension + 0.2 * abs(combined_arousal), 0.1, 0.95), 4),
        "expression_curve": "arch" if not is_divergent else "wave",
    }

    # 9. Articulation
    if combined_tension >= 0.7 and combined_arousal >= 0.3:
        art_style = "marcato"
        note_len_ratio = 0.65
    elif axes["straight_ratio"] > 0.65 and combined_arousal > 0.2:
        art_style = "staccato"
        note_len_ratio = 0.50
    elif axes["curve_ratio"] > 0.55 or combined_arousal < 0.0:
        art_style = "legato"
        note_len_ratio = 0.92
    else:
        art_style = "portato"
        note_len_ratio = 0.78

    articulation = {
        "style": art_style,
        "note_length_ratio": round(note_len_ratio, 4),
        "humanize_timing": round(_clamp(0.15 + 0.45 * axes["curve_ratio"], 0.05, 0.7), 4),
        "humanize_velocity": round(_clamp(0.20 + 0.40 * combined_tension, 0.1, 0.75), 4),
    }

    return {
        "BPM": bpm,
        "Key": key,
        "Scale": scale,
        "scale_intervals": scale_intervals,
        "Chord": chord,
        "Rhythm": rhythm,
        "Melody": melody,
        "Harmony": harmony,
        "Instrument": instrument,
        "Dynamics": dynamics,
        "Articulation": articulation,
        "Duration": config.default_duration_sec,
        "analysis_summary": {
            "image_valence": axes["image_valence"],
            "image_arousal": axes["image_arousal"],
            "image_tension": axes["image_tension"],
            "emotion_state": emotion_state.to_dict(),
            "combined_valence": round(combined_valence, 4),
            "combined_arousal": round(combined_arousal, 4),
            "combined_tension": round(combined_tension, 4),
            "image_emotion_divergence": round(divergence, 4),
            "is_divergent": is_divergent,
        },
    }


def map_features_with_ai_assistance(
    image_features: dict[str, Any],
    image_rgb: Any | None = None,
    emotions: str | list[str] | dict[str, float] | EmotionState | None = None,
    free_text: str = "",
    config: MappingConfig = DEFAULT_CONFIG,
    use_ai: bool = True,
    model: str | None = None,
    api_key: str | None = None,
    client: Any | None = None,
) -> dict[str, Any]:
    """Run Stage 2 rule-based mapping and optionally enhance with Stage 5 OpenAI assistance.

    Always preserves the pure rule-based result alongside the AI-assisted result
    so callers can compare before/after AI integration and fall back safely.
    """
    if isinstance(emotions, EmotionState):
        emotion_state = emotions
    else:
        emotion_state = parse_emotion_input(emotions=emotions, free_text=free_text, config=config)

    rule_based_params = map_features_to_music_parameters(
        image_features=image_features,
        emotions=emotion_state,
        config=config,
    )

    if not use_ai:
        return {
            "final_params": rule_based_params,
            "rule_based_params": rule_based_params,
            "ai_assisted_params": None,
            "scene_analysis": None,
            "emotion_analysis": None,
            "comparison_changes": [],
            "ai_enabled": False,
            "ai_active": False,
            "fallback_notices": [],
        }

    from ai_analysis.emotion_analysis import analyze_emotion_with_ai
    from ai_analysis.music_parameter_assistance import (
        assist_music_parameters_with_ai,
        compute_parameter_diff,
    )
    from ai_analysis.scene_analysis import analyze_scene_with_ai

    fallback_notices: list[str] = []

    if image_rgb is not None:
        scene_res = analyze_scene_with_ai(
            image_rgb=image_rgb,
            image_features=image_features,
            model=model,
            api_key=api_key,
            client=client,
        )
    else:
        scene_res = {
            "scene_summary": "画像配列が渡されなかったためシーン解析をスキップしました",
            "atmosphere": "",
            "detected_motifs": [],
            "suggested_mood_axes": {"valence": 0.0, "arousal": 0.0, "tension": 0.3},
            "suggested_instruments": [],
            "ai_used": False,
            "model": None,
            "fallback_reason": "image_rgb が未指定のためルールベース処理を使用しました。",
        }

    if scene_res.get("fallback_reason"):
        fallback_notices.append(str(scene_res["fallback_reason"]))

    emotion_res = analyze_emotion_with_ai(
        emotion_state=emotion_state,
        scene_analysis=scene_res,
        model=model,
        api_key=api_key,
        client=client,
    )
    if emotion_res.get("fallback_reason") and (emotion_state.emotions or emotion_state.free_text.strip()):
        fallback_notices.append(str(emotion_res["fallback_reason"]))

    # If AI organized nuanced emotion axes (e.g. from subtle free text), blend into Stage 2 base
    if emotion_res.get("ai_used"):
        nuanced_state = EmotionState(
            emotions=emotion_res["organized_emotions"] or emotion_state.emotions,
            free_text=emotion_state.free_text,
            detected_from_text=emotion_state.detected_from_text,
            valence=float(emotion_res["nuanced_valence"]),
            arousal=float(emotion_res["nuanced_arousal"]),
            tension=float(emotion_res["nuanced_tension"]),
            warmth=emotion_state.warmth,
            intensity=1.0 if (emotion_res["organized_emotions"] or emotion_state.free_text.strip()) else emotion_state.intensity,
            is_mixed=len(emotion_res["organized_emotions"]) >= 2 or emotion_state.is_mixed,
        )
        base_for_ai = map_features_to_music_parameters(
            image_features=image_features,
            emotions=nuanced_state,
            config=config,
        )
    else:
        base_for_ai = rule_based_params

    ai_assisted_params = assist_music_parameters_with_ai(
        base_params=base_for_ai,
        image_features=image_features,
        scene_analysis=scene_res,
        emotion_analysis=emotion_res,
        config=config,
        model=model,
        api_key=api_key,
        client=client,
    )
    if ai_assisted_params.get("ai_assistance", {}).get("fallback_reason"):
        fallback_notices.append(str(ai_assisted_params["ai_assistance"]["fallback_reason"]))

    any_ai_used = bool(
        scene_res.get("ai_used")
        or emotion_res.get("ai_used")
        or ai_assisted_params.get("ai_assistance", {}).get("ai_used")
    )

    final_params = ai_assisted_params if any_ai_used else rule_based_params
    comparison_changes = compute_parameter_diff(rule_based_params, final_params)

    # Deduplicate fallback notices while preserving order
    unique_notices = list(dict.fromkeys(fallback_notices))

    return {
        "final_params": final_params,
        "rule_based_params": rule_based_params,
        "ai_assisted_params": ai_assisted_params,
        "scene_analysis": scene_res,
        "emotion_analysis": emotion_res,
        "comparison_changes": comparison_changes,
        "ai_enabled": True,
        "ai_active": any_ai_used,
        "fallback_notices": unique_notices,
    }
