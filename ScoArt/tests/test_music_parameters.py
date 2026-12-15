"""Verification tests for ScoArt Stage 2 (music_parameters)."""

from __future__ import annotations

from pathlib import Path

from music_parameters import (
    DEFAULT_CONFIG,
    MappingConfig,
    load_config,
    map_features_to_music_parameters,
    parse_emotion_input,
    save_config,
)


def _sample_features(
    brightness: float = 0.75,
    saturation: float = 0.7,
    warm: float = 0.65,
    cool: float = 0.15,
    visual_density: float = 0.5,
    edge_density: float = 0.08,
    straight_ratio: float = 0.4,
    curve_ratio: float = 0.6,
    line_regularity: float = 0.6,
    hue_deg: float = 35.0,
) -> dict:
    return {
        "color": {
            "hue_circular_mean_deg": hue_deg,
            "warm_cool_ratio": {"warm": warm, "cool": cool, "neutral": max(0.0, 1.0 - warm - cool)},
            "color_contrast": 0.45,
        },
        "brightness": {
            "mean_brightness": brightness,
            "mean_saturation": saturation,
            "rms_contrast": 0.22,
        },
        "edge": {
            "edge_density": edge_density,
            "edge_strength_mean": 0.2,
        },
        "shape": {
            "straight_line_ratio": straight_ratio,
            "curve_ratio": curve_ratio,
            "line_regularity": line_regularity,
            "line_intersection_ratio": 0.2,
        },
        "composition": {
            "visual_density": visual_density,
            "whitespace_ratio": max(0.0, 1.0 - visual_density),
            "left_right_balance": {"balance_score": 0.85},
            "top_bottom_balance": {"balance_score": 0.85},
        },
    }


def test_required_section8_parameters_present() -> None:
    features = _sample_features()
    params = map_features_to_music_parameters(features, emotions="嬉しい")

    required_keys = {
        "BPM",
        "Key",
        "Scale",
        "Chord",
        "Rhythm",
        "Melody",
        "Harmony",
        "Instrument",
        "Dynamics",
        "Articulation",
        "Duration",
    }
    assert required_keys.issubset(params.keys())
    assert DEFAULT_CONFIG.min_bpm <= params["BPM"] <= DEFAULT_CONFIG.max_bpm
    assert params["Duration"] == 60
    assert len(params["Instrument"]["ensemble"]) >= 3


def test_image_differences_change_parameters() -> None:
    bright_warm = _sample_features(
        brightness=0.88, saturation=0.8, warm=0.75, cool=0.1, visual_density=0.7, hue_deg=25.0
    )
    dark_cool = _sample_features(
        brightness=0.18, saturation=0.25, warm=0.05, cool=0.75, visual_density=0.2, hue_deg=220.0
    )

    p_bright = map_features_to_music_parameters(bright_warm)
    p_dark = map_features_to_music_parameters(dark_cool)

    assert p_bright["BPM"] > p_dark["BPM"]
    assert p_bright["Key"] != p_dark["Key"]
    assert p_bright["Scale"] != p_dark["Scale"]
    assert p_bright["Dynamics"]["velocity_mean"] > p_dark["Dynamics"]["velocity_mean"]


def test_user_emotion_reflected_on_same_image() -> None:
    features = _sample_features()
    p_joy = map_features_to_music_parameters(features, emotions="楽しい")
    p_lonely = map_features_to_music_parameters(features, emotions="寂しい")

    assert p_joy["BPM"] > p_lonely["BPM"]
    assert p_joy["analysis_summary"]["combined_valence"] > p_lonely["analysis_summary"]["combined_valence"]
    assert p_joy["Dynamics"]["velocity_mean"] > p_lonely["Dynamics"]["velocity_mean"]


def test_multiple_emotions_and_free_text() -> None:
    # Weighted multiple emotions
    multi_state = parse_emotion_input(emotions={"嬉しい": 0.6, "懐かしい": 0.4})
    assert multi_state.is_mixed is True
    assert abs(sum(multi_state.emotions.values()) - 1.0) < 1e-3

    # Free-text input (Japanese & English)
    text_state = parse_emotion_input(free_text="少し切なくて、でも懐かしい気持ちになる")
    assert "寂しい" in text_state.detected_from_text
    assert "懐かしい" in text_state.detected_from_text
    assert text_state.intensity > 0.0


def test_image_emotion_divergence_reflects_both() -> None:
    # Bright, warm image + sad user emotion -> must NOT be purely bright or purely dark
    bright_img = _sample_features(brightness=0.9, saturation=0.75, warm=0.7, cool=0.1)
    p_bright_sad = map_features_to_music_parameters(bright_img, emotions="悲しい")
    p_bright_happy = map_features_to_music_parameters(bright_img, emotions="幸福")

    summary = p_bright_sad["analysis_summary"]
    assert summary["is_divergent"] is True
    assert summary["image_emotion_divergence"] > 0.25
    assert p_bright_sad["Chord"]["category"] == "bittersweet_divergent"
    assert p_bright_sad["Harmony"]["dissonance_level"] > p_bright_happy["Harmony"]["dissonance_level"]


def test_no_over_reliance_on_single_feature() -> None:
    # Changing ONLY brightness while keeping all other features & emotion fixed
    # should shift valence moderately, not flip the entire composition to extremes
    f_high_bri = _sample_features(brightness=0.85, warm=0.2, cool=0.6, visual_density=0.2, saturation=0.3)
    f_low_bri = _sample_features(brightness=0.25, warm=0.2, cool=0.6, visual_density=0.2, saturation=0.3)

    p_high = map_features_to_music_parameters(f_high_bri, emotions="安心")
    p_low = map_features_to_music_parameters(f_low_bri, emotions="安心")

    bpm_diff = abs(p_high["BPM"] - p_low["BPM"])
    assert 0 < bpm_diff < 20


def test_configurable_mapping_criteria(tmp_path: Path) -> None:
    custom = MappingConfig.from_dict({"base_bpm": 120.0, "default_duration_sec": 75})
    cfg_path = save_config(custom, tmp_path / "custom_config.json")
    loaded = load_config(cfg_path)

    features = _sample_features()
    p_default = map_features_to_music_parameters(features, emotions="安心", config=DEFAULT_CONFIG)
    p_custom = map_features_to_music_parameters(features, emotions="安心", config=loaded)

    assert p_custom["BPM"] > p_default["BPM"]
    assert p_custom["Duration"] == 75
