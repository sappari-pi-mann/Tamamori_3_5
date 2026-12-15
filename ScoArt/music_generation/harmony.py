"""Harmony, chord progression, voice leading, bass, and pad generation (Stage 3)."""

from __future__ import annotations

import random
import re
from typing import Any

from music_generation.arrangement import get_section_for_bar
from music_generation.instrument import clamp_to_instrument_range

KEY_TO_SEMITONE: dict[str, int] = {
    "C": 0,
    "C#": 1,
    "Db": 1,
    "D": 2,
    "D#": 3,
    "Eb": 3,
    "E": 4,
    "F": 5,
    "F#": 6,
    "Gb": 6,
    "G": 7,
    "G#": 8,
    "Ab": 8,
    "A": 9,
    "A#": 10,
    "Bb": 10,
    "B": 11,
}

ROMAN_BASE_OFFSETS: dict[str, int] = {
    "I": 0,
    "II": 2,
    "III": 4,
    "IV": 5,
    "V": 7,
    "VI": 9,
    "VII": 11,
}


def parse_roman_chord(symbol: str, key_semitone: int, scale_intervals: list[int]) -> tuple[int, list[int]]:
    """Parse a Roman numeral chord symbol into (root_pc, sorted_intervals_from_root)."""
    clean = symbol.strip()
    # Handle slash chords like "V/vii" -> use numerator root shifted relative to key
    if "/" in clean:
        num, _denom = clean.split("/", 1)
        clean = num

    accidental = 0
    if clean.startswith("b"):
        accidental = -1
        clean = clean[1:]
    elif clean.startswith("#"):
        accidental = 1
        clean = clean[1:]

    m = re.match(r"^(vii|vi|iv|v|iii|ii|i|VII|VI|IV|V|III|II|I)(.*)$", clean)
    if not m:
        return key_semitone, [0, 4, 7]

    numeral, suffix = m.group(1), m.group(2)
    is_minor = numeral.islower()
    base_offset = ROMAN_BASE_OFFSETS.get(numeral.upper(), 0)
    # Adjust diatonic degree for minor scales if no explicit accidental
    if accidental == 0 and is_minor and numeral.upper() in ("III", "VI", "VII"):
        if base_offset not in scale_intervals and (base_offset - 1) in scale_intervals:
            base_offset -= 1

    root_pc = (key_semitone + base_offset + accidental) % 12

    if suffix.startswith("m") and not suffix.startswith("maj"):
        is_minor = True

    if "sus4" in suffix:
        intervals = [0, 5, 7]
    elif is_minor:
        intervals = [0, 3, 7]
    else:
        intervals = [0, 4, 7]

    if "maj7" in suffix or "M7" in suffix:
        intervals.append(11)
    elif "7" in suffix:
        intervals.append(10)

    if "add9" in suffix:
        intervals.append(14)
    elif "alt" in suffix:
        intervals.extend([10, 13])

    return root_pc, sorted(set(intervals))


def _voice_lead_chord(
    root_pc: int,
    intervals: list[int],
    prev_voicing: list[int] | None,
    center_midi: int = 60,
) -> list[int]:
    """Build a chord voicing using smooth voice leading from prev_voicing."""
    target_pcs = [(root_pc + iv) % 12 for iv in intervals]

    if prev_voicing is None:
        base = 48 + root_pc
        if base < 52:
            base += 12
        voicing = [base + iv for iv in intervals]
        return sorted(voicing)

    prev_mean = sum(prev_voicing) / float(len(prev_voicing))
    target_center = 0.6 * center_midi + 0.4 * prev_mean

    chosen: list[int] = []
    for pc in target_pcs:
        candidates = [pc + 12 * octv for octv in range(3, 7)]
        best = min(
            candidates,
            key=lambda p: (
                min(abs(p - pv) for pv in prev_voicing)
                + 0.35 * abs(p - target_center)
            ),
        )
        # Avoid exact pitch collision inside the chord
        while best in chosen:
            best += 12
        chosen.append(best)

    return sorted(chosen)


def generate_harmony_and_bass(
    music_params: dict[str, Any],
    arrangement: dict[str, Any],
    role_assignments: dict[str, dict[str, Any]],
    rng: random.Random,
) -> dict[str, Any]:
    """Generate chord timeline, harmony voicings, bass line, and pad layers."""
    key_name = str(music_params.get("Key", "C"))
    key_pc = KEY_TO_SEMITONE.get(key_name, 0)
    scale_intervals = list(music_params.get("scale_intervals", [0, 2, 4, 5, 7, 9, 11]))

    chord_cfg = music_params.get("Chord", {})
    progression: list[str] = list(chord_cfg.get("progression", ["I", "V", "vi", "IV"]))
    if not progression:
        progression = ["I", "V", "vi", "IV"]
    harmonic_rhythm_bars = max(1, int(chord_cfg.get("harmonic_rhythm_bars", 1)))

    harmony_cfg = music_params.get("Harmony", {})
    base_dissonance = float(harmony_cfg.get("dissonance_level", 0.3))
    voicing_density = int(harmony_cfg.get("voicing_density", 3))

    dyn_cfg = music_params.get("Dynamics", {})
    base_vel = int(dyn_cfg.get("velocity_mean", 76))
    art_cfg = music_params.get("Articulation", {})
    note_len_ratio = float(art_cfg.get("note_length_ratio", 0.8))
    humanize_t = float(art_cfg.get("humanize_timing", 0.15))
    humanize_v = float(art_cfg.get("humanize_velocity", 0.2))
    groove = str(music_params.get("Rhythm", {}).get("groove", "straight"))

    beats_per_bar = float(arrangement["beats_per_bar"])
    total_bars = int(arrangement["total_bars"])
    sections = arrangement["sections"]

    harm_assign = role_assignments.get("harmony")
    bass_assign = role_assignments.get("bass")
    pad_assign = role_assignments.get("pad")

    chord_timeline: list[dict[str, Any]] = []
    harmony_events: list[dict[str, Any]] = []
    bass_events: list[dict[str, Any]] = []
    pad_events: list[dict[str, Any]] = []

    prev_voicing: list[int] | None = None
    is_minor_scale = 3 in scale_intervals and 4 not in scale_intervals

    for bar_idx in range(total_bars):
        section = get_section_for_bar(sections, bar_idx)
        prog_idx = (bar_idx // harmonic_rhythm_bars) % len(progression)
        symbol = progression[prog_idx]

        # Resolve final bars of outro onto stable tonic chord
        if section.name == "outro" and bar_idx >= section.end_bar - 2:
            symbol = "i" if is_minor_scale else "I"

        root_pc, intervals = parse_roman_chord(symbol, key_pc, scale_intervals)

        # Controlled dissonance: enrich or resolve depending on section
        eff_diss = base_dissonance * section.dissonance_scale
        if section.name != "outro":
            if (voicing_density >= 4 or eff_diss > 0.45) and len(intervals) < 4:
                # Add 7th or major 9th color tone
                color_iv = 11 if (eff_diss > 0.60 and not is_minor_scale) else 10 if is_minor_scale else 14
                if color_iv not in intervals:
                    intervals = sorted(intervals + [color_iv])
            if eff_diss > 0.72 and section.name == "climax" and 14 not in intervals:
                intervals = sorted(intervals + [13 if is_minor_scale else 14])

        voicing = _voice_lead_chord(root_pc, intervals, prev_voicing)
        prev_voicing = voicing

        bar_start = bar_idx * beats_per_bar
        chord_timeline.append(
            {
                "bar": bar_idx,
                "start_beat": bar_start,
                "symbol": symbol,
                "root_pc": root_pc,
                "pitches": voicing,
                "section": section.name,
            }
        )

        # Harmony track events
        if harm_assign and "harmony" in section.active_roles:
            vel_base = int(round(base_vel * 0.76 * section.velocity_scale))
            if groove == "flowing" or note_len_ratio >= 0.85:
                # Gentle broken-chord / arpeggiated accompaniment
                step = beats_per_bar / float(max(3, len(voicing)))
                for idx, p in enumerate(voicing):
                    clamped_p = clamp_to_instrument_range(p, harm_assign["instrument"], (48, 79))
                    t_offset = rng.uniform(-0.02, 0.02) * humanize_t
                    v_offset = int(round(rng.uniform(-5, 5) * humanize_v))
                    start_b = max(0.0, bar_start + idx * step + t_offset)
                    dur_b = max(0.4, (beats_per_bar - idx * step) * 0.92)
                    harmony_events.append(
                        {
                            "role": "harmony",
                            "instrument": harm_assign["instrument"],
                            "channel": harm_assign["channel"],
                            "pitch": clamped_p,
                            "start_beat": round(start_b, 4),
                            "duration_beats": round(dur_b, 4),
                            "velocity": max(30, min(115, vel_base + v_offset)),
                        }
                    )
            else:
                # Rhythmic chord pulses on beat 1 (and beat 3 in 4/4 during climax/dev)
                pulse_beats = [0.0]
                if beats_per_bar >= 4.0 and section.name in ("development", "climax"):
                    pulse_beats.append(2.0)
                pulse_len = (beats_per_bar / len(pulse_beats)) * max(0.55, note_len_ratio)
                for pb in pulse_beats:
                    for p in voicing:
                        clamped_p = clamp_to_instrument_range(p, harm_assign["instrument"], (48, 79))
                        t_offset = rng.uniform(-0.02, 0.02) * humanize_t
                        v_offset = int(round(rng.uniform(-5, 5) * humanize_v))
                        harmony_events.append(
                            {
                                "role": "harmony",
                                "instrument": harm_assign["instrument"],
                                "channel": harm_assign["channel"],
                                "pitch": clamped_p,
                                "start_beat": round(max(0.0, bar_start + pb + t_offset), 4),
                                "duration_beats": round(max(0.35, pulse_len), 4),
                                "velocity": max(30, min(115, vel_base + v_offset)),
                            }
                        )

        # Bass track events
        if bass_assign and "bass" in section.active_roles:
            bass_root = clamp_to_instrument_range(36 + root_pc, bass_assign["instrument"], (31, 55))
            bass_fifth = clamp_to_instrument_range(bass_root + 7, bass_assign["instrument"], (31, 55))
            vel_bass = int(round(base_vel * 0.88 * section.velocity_scale))

            if section.name == "outro" or beats_per_bar < 4.0:
                bass_pattern = [(0.0, beats_per_bar * 0.92, bass_root)]
            elif section.name == "climax":
                bass_pattern = [
                    (0.0, 1.4, bass_root),
                    (1.5, 0.9, bass_root),
                    (2.5, 0.9, bass_fifth),
                    (3.5, 0.45, bass_root + 12 if bass_root + 12 <= 55 else bass_fifth),
                ]
            else:
                bass_pattern = [
                    (0.0, 1.85, bass_root),
                    (2.0, 1.80, bass_fifth),
                ]

            for offset_b, dur_b, pitch_b in bass_pattern:
                if offset_b >= beats_per_bar:
                    continue
                t_off = rng.uniform(-0.015, 0.015) * humanize_t
                v_off = int(round(rng.uniform(-4, 4) * humanize_v))
                bass_events.append(
                    {
                        "role": "bass",
                        "instrument": bass_assign["instrument"],
                        "channel": bass_assign["channel"],
                        "pitch": pitch_b,
                        "start_beat": round(max(0.0, bar_start + offset_b + t_off), 4),
                        "duration_beats": round(max(0.3, min(dur_b, beats_per_bar - offset_b)), 4),
                        "velocity": max(35, min(115, vel_bass + v_off)),
                    }
                )

        # Pad track events (sustained on chord changes or every 2 bars)
        if pad_assign and "pad" in section.active_roles and (bar_idx % harmonic_rhythm_bars == 0):
            span_bars = min(harmonic_rhythm_bars, total_bars - bar_idx)
            pad_dur = span_bars * beats_per_bar * 0.98
            vel_pad = int(round(base_vel * 0.62 * section.velocity_scale))
            for p in voicing[:3]:
                clamped_p = clamp_to_instrument_range(p, pad_assign["instrument"], (52, 76))
                pad_events.append(
                    {
                        "role": "pad",
                        "instrument": pad_assign["instrument"],
                        "channel": pad_assign["channel"],
                        "pitch": clamped_p,
                        "start_beat": round(bar_start, 4),
                        "duration_beats": round(pad_dur, 4),
                        "velocity": max(25, min(95, vel_pad)),
                    }
                )

    return {
        "chord_timeline": chord_timeline,
        "harmony_events": harmony_events,
        "bass_events": bass_events,
        "pad_events": pad_events,
    }
