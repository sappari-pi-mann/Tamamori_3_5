"""Verification tests for ScoArt Stage 3 (music_generation)."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from music_generation import (
    get_instrument_spec,
    generate_music,
    generate_song_data,
)
from music_parameters import map_features_to_music_parameters


def _sample_features(
    brightness: float = 0.72,
    saturation: float = 0.68,
    warm: float = 0.6,
    cool: float = 0.2,
    visual_density: float = 0.52,
    curve_ratio: float = 0.55,
    hue_deg: float = 40.0,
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
            "rms_contrast": 0.25,
        },
        "edge": {
            "edge_density": 0.08,
            "edge_strength_mean": 0.22,
        },
        "shape": {
            "straight_line_ratio": 1.0 - curve_ratio,
            "curve_ratio": curve_ratio,
            "line_regularity": 0.55,
            "line_intersection_ratio": 0.2,
        },
        "composition": {
            "visual_density": visual_density,
            "whitespace_ratio": max(0.0, 1.0 - visual_density),
            "left_right_balance": {"balance_score": 0.85},
            "top_bottom_balance": {"balance_score": 0.85},
        },
    }


def test_rhythm_melody_harmony_and_multi_instrument_roles() -> None:
    params = map_features_to_music_parameters(_sample_features(), emotions="楽しい")
    song = generate_song_data(params, seed=42)

    roles_present = {ev["role"] for ev in song["events"]}
    assert {"melody", "harmony", "bass", "rhythm", "pad"}.issubset(roles_present)

    # Distinct MIDI channels for melodic roles (percussion is channel 9)
    melodic_channels = [
        info["channel"]
        for info in song["role_assignments"].values()
        if not info["is_percussion"]
    ]
    assert len(melodic_channels) == len(set(melodic_channels))

    # Every melodic note must stay within its instrument's playable MIDI pitch range
    for ev in song["events"]:
        spec = get_instrument_spec(ev["instrument"])
        if not spec.is_percussion:
            assert spec.min_midi <= ev["pitch"] <= spec.max_midi

    # Instrument mix balance: melody should have >= pad volume scaling
    assert song["role_assignments"]["melody"]["volume_scale"] > song["role_assignments"]["pad"]["volume_scale"]


def test_song_duration_and_four_part_structure() -> None:
    params = map_features_to_music_parameters(_sample_features(), emotions="安心")
    song = generate_song_data(params, seed=7)

    # Approximately 1 minute
    assert 50.0 <= song["estimated_duration_sec"] <= 72.0

    section_names = [s["name"] for s in song["sections"]]
    assert section_names == ["intro", "development", "climax", "outro"]

    # Climax must have higher velocity scaling than intro and outro
    by_name = {s["name"]: s for s in song["sections"]}
    assert by_name["climax"]["velocity_scale"] > by_name["intro"]["velocity_scale"]
    assert by_name["climax"]["velocity_scale"] > by_name["outro"]["velocity_scale"]


def test_dissonance_expression_and_outro_resolution() -> None:
    # Divergent bright image + sad emotion -> higher dissonance in mid-song, resolves in outro
    bright_img = _sample_features(brightness=0.9, saturation=0.75, warm=0.7, cool=0.1)
    params_divergent = map_features_to_music_parameters(bright_img, emotions="悲しい")
    params_calm = map_features_to_music_parameters(bright_img, emotions="幸福")

    song_div = generate_song_data(params_divergent, seed=11)
    song_calm = generate_song_data(params_calm, seed=11)

    climax_chords_div = [c for c in song_div["chord_timeline"] if c["section"] == "climax"]
    climax_chords_calm = [c for c in song_calm["chord_timeline"] if c["section"] == "climax"]

    avg_chord_size_div = float(np.mean([len(c["pitches"]) for c in climax_chords_div]))
    avg_chord_size_calm = float(np.mean([len(c["pitches"]) for c in climax_chords_calm]))
    assert avg_chord_size_div >= avg_chord_size_calm

    # Final outro chord resolves onto stable tonic symbol ("I" or "i")
    assert song_div["chord_timeline"][-1]["symbol"] in ("I", "i")


def test_midi_and_playable_wav_generation(tmp_path: Path) -> None:
    params = map_features_to_music_parameters(_sample_features(), emotions="懐かしい")
    result = generate_music(
        params,
        output_dir=tmp_path,
        basename="test_piece",
        seed=42,
    )

    midi_path = Path(result["midi_path"])
    wav_path = Path(result["wav_path"])
    assert midi_path.is_file() and midi_path.stat().st_size > 100
    assert wav_path.is_file() and wav_path.stat().st_size > 100_000
    assert 50.0 <= result["actual_duration_sec"] <= 75.0

    # Verify WAV PCM audio is audible, non-clipping, and continuous (no dead middle gap)
    with wave.open(str(wav_path), "rb") as wf:
        assert wf.getnchannels() == 2
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 44100
        raw = wf.readframes(wf.getnframes())

    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    peak = float(np.max(np.abs(samples)))
    assert 0.1 < peak <= 0.99

    # Check middle 30 seconds has active audio energy (does not cut off prematurely)
    mid_start = len(samples) // 4
    mid_end = (3 * len(samples)) // 4
    mid_rms = float(np.sqrt(np.mean(samples[mid_start:mid_end] ** 2)))
    assert mid_rms > 0.01
