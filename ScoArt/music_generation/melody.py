"""Structured motivic melody generation module for ScoArt (Stage 3)."""

from __future__ import annotations

import random
from typing import Any

from music_generation.arrangement import get_section_for_bar
from music_generation.harmony import KEY_TO_SEMITONE
from music_generation.instrument import clamp_to_instrument_range


def _build_scale_pitches(key_pc: int, scale_intervals: list[int], low: int, high: int) -> list[int]:
    """Return all MIDI pitches belonging to the key+scale inside [low, high]."""
    pcs = {(key_pc + iv) % 12 for iv in scale_intervals}
    return [p for p in range(low, high + 1) if (p % 12) in pcs]


def _nearest_scale_pitch(target: int, scale_pitches: list[int]) -> int:
    return min(scale_pitches, key=lambda p: abs(p - target))


def _nearest_chord_tone(target: int, chord_pcs: set[int], scale_pitches: list[int]) -> int:
    chord_candidates = [p for p in scale_pitches if (p % 12) in chord_pcs]
    if not chord_candidates:
        return _nearest_scale_pitch(target, scale_pitches)
    return min(chord_candidates, key=lambda p: abs(p - target))


def _generate_bar_rhythm(
    beats_per_bar: float,
    note_density: float,
    rest_ratio: float,
    groove: str,
    rng: random.Random,
) -> list[tuple[float, float]]:
    """Create rhythmic slots (offset_beat, duration_beat) for one bar of melody."""
    slots: list[tuple[float, float]] = []
    pos = 0.0
    possible_durs = [0.5, 1.0, 1.5, 2.0] if beats_per_bar >= 4.0 else [0.5, 1.0, 1.5]

    while pos < beats_per_bar - 1e-4:
        remaining = beats_per_bar - pos
        # Decide whether to rest
        if pos > 0.0 and rng.random() < rest_ratio * 0.55:
            rest_len = min(remaining, 0.5 if note_density > 0.55 else 1.0)
            pos += rest_len
            continue

        if note_density >= 0.72:
            weights = [0.50, 0.35, 0.10, 0.05][: len(possible_durs)]
        elif note_density >= 0.45:
            weights = [0.25, 0.45, 0.20, 0.10][: len(possible_durs)]
        else:
            weights = [0.10, 0.35, 0.25, 0.30][: len(possible_durs)]

        dur = rng.choices(possible_durs, weights=weights, k=1)[0]
        dur = min(dur, remaining)
        if dur < 0.25:
            break

        swing_shift = 0.08 if (groove == "swing" and abs((pos % 1.0) - 0.5) < 0.05) else 0.0
        slots.append((pos + swing_shift, dur))
        pos += dur

    return slots


def _contour_target_bias(contour: str, progress: float) -> float:
    """Return normalized pitch bias [-1, 1] along a phrase or section progress [0, 1]."""
    if contour == "ascending":
        return -0.5 + 1.1 * progress
    if contour == "descending":
        return 0.6 - 1.1 * progress
    if contour == "arch":
        return -0.3 + 1.2 * (1.0 - abs(2.0 * progress - 1.0))
    if contour == "leaping":
        return 0.6 * (1.0 if int(progress * 4) % 2 == 0 else -1.0)
    # wave
    return 0.45 * (1.0 if progress < 0.5 else -0.7)


def generate_melody_track(
    music_params: dict[str, Any],
    arrangement: dict[str, Any],
    chord_timeline: list[dict[str, Any]],
    role_assignments: dict[str, dict[str, Any]],
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Generate a cohesive, motivic melody line with phrase breathing and expression."""
    mel_assign = role_assignments.get("melody")
    if not mel_assign:
        return []

    key_name = str(music_params.get("Key", "C"))
    key_pc = KEY_TO_SEMITONE.get(key_name, 0)
    scale_intervals = list(music_params.get("scale_intervals", [0, 2, 4, 5, 7, 9, 11]))

    mel_cfg = music_params.get("Melody", {})
    pref_range = tuple(mel_cfg.get("pitch_range", [60, 79]))
    contour = str(mel_cfg.get("contour", "arch"))
    stepwise_ratio = float(mel_cfg.get("stepwise_ratio", 0.7))
    note_density = float(mel_cfg.get("note_density", 0.55))
    repetition = float(mel_cfg.get("repetition", 0.5))

    rhythm_cfg = music_params.get("Rhythm", {})
    rest_ratio = float(rhythm_cfg.get("rest_ratio", 0.25))
    groove = str(rhythm_cfg.get("groove", "straight"))

    dyn_cfg = music_params.get("Dynamics", {})
    base_vel = int(dyn_cfg.get("velocity_mean", 78))

    art_cfg = music_params.get("Articulation", {})
    note_len_ratio = float(art_cfg.get("note_length_ratio", 0.85))
    humanize_t = float(art_cfg.get("humanize_timing", 0.15))
    humanize_v = float(art_cfg.get("humanize_velocity", 0.2))

    beats_per_bar = float(arrangement["beats_per_bar"])
    total_bars = int(arrangement["total_bars"])
    sections = arrangement["sections"]

    scale_pitches = _build_scale_pitches(
        key_pc, scale_intervals, max(48, pref_range[0] - 5), min(92, pref_range[1] + 5)
    )
    if not scale_pitches:
        scale_pitches = list(range(60, 73))

    mid_idx = len(scale_pitches) // 2
    motif_intervals: list[int] = []  # Scale-degree steps for 2-bar motif reuse
    motif_rhythms: list[list[tuple[float, float]]] = []

    # Build a 2-bar rhythmic + interval seed motif
    for _ in range(2):
        r_bar = _generate_bar_rhythm(beats_per_bar, note_density, rest_ratio, groove, rng)
        if not r_bar:
            r_bar = [(0.0, beats_per_bar * 0.75)]
        motif_rhythms.append(r_bar)
        for _slot in r_bar:
            step = rng.choice([-2, -1, 0, 1, 2]) if rng.random() < stepwise_ratio else rng.choice([-4, -3, 3, 4])
            motif_intervals.append(step)

    events: list[dict[str, Any]] = []
    cur_scale_idx = mid_idx
    motif_step_cursor = 0

    for bar_idx in range(total_bars):
        section = get_section_for_bar(sections, bar_idx)
        if "melody" not in section.active_roles:
            continue

        chord_info = chord_timeline[bar_idx]
        chord_pcs = {p % 12 for p in chord_info["pitches"]}
        bar_start = bar_idx * beats_per_bar

        # Phrase breathing: leave space at the end of every 4-bar phrase
        is_phrase_end = (bar_idx % 4 == 3)
        is_final_bar = (bar_idx == total_bars - 1)

        if is_final_bar:
            # Resolve calmly on tonic or chord tone
            final_pitch = _nearest_chord_tone(scale_pitches[mid_idx], {key_pc}, scale_pitches)
            final_pitch = clamp_to_instrument_range(final_pitch, mel_assign["instrument"], (pref_range[0], pref_range[1]))
            events.append(
                {
                    "role": "melody",
                    "instrument": mel_assign["instrument"],
                    "channel": mel_assign["channel"],
                    "pitch": final_pitch,
                    "start_beat": round(bar_start, 4),
                    "duration_beats": round(beats_per_bar * 0.92, 4),
                    "velocity": max(35, min(110, int(round(base_vel * 0.65)))),
                }
            )
            continue

        # Decide whether to repeat motif rhythm or generate fresh variation
        use_motif = rng.random() < repetition and section.name != "outro"
        if use_motif:
            slots = list(motif_rhythms[bar_idx % 2])
        else:
            eff_density = max(0.2, min(0.95, note_density * section.density_scale))
            eff_rest = min(0.65, rest_ratio + (0.2 if section.name == "outro" else 0.0))
            slots = _generate_bar_rhythm(beats_per_bar, eff_density, eff_rest, groove, rng)

        if is_phrase_end and len(slots) > 1:
            # Trim last slot to allow natural breathing room between phrases
            slots = slots[:-1]

        phrase_progress = (bar_idx % 4) / 3.0
        bias = _contour_target_bias(contour, phrase_progress)
        target_idx = int(round(mid_idx + bias * (len(scale_pitches) * 0.28)))
        target_idx = max(0, min(len(scale_pitches) - 1, target_idx))

        for slot_idx, (off_b, dur_b) in enumerate(slots):
            # Stepwise/motivic pitch motion
            if use_motif and motif_intervals:
                step = motif_intervals[motif_step_cursor % len(motif_intervals)]
                motif_step_cursor += 1
            elif rng.random() < stepwise_ratio:
                direction = 1 if target_idx >= cur_scale_idx else -1
                step = direction * rng.choice([1, 1, 2])
            else:
                step = rng.choice([-4, -3, 3, 4])

            cur_scale_idx = max(0, min(len(scale_pitches) - 1, cur_scale_idx + step))
            raw_pitch = scale_pitches[cur_scale_idx]

            # Snap strong beats (beat 0 or beat 2) toward chord tones for harmonic coherence
            if slot_idx == 0 or abs(off_b - 2.0) < 0.15:
                raw_pitch = _nearest_chord_tone(raw_pitch, chord_pcs, scale_pitches)
                cur_scale_idx = scale_pitches.index(raw_pitch) if raw_pitch in scale_pitches else cur_scale_idx

            # Climax lift
            shifted = raw_pitch + (section.register_shift if section.name == "climax" else 0)
            final_pitch = clamp_to_instrument_range(
                shifted,
                mel_assign["instrument"],
                (pref_range[0], min(90, pref_range[1] + (7 if section.name == "climax" else 0))),
            )

            # Articulation & humanization
            t_off = rng.uniform(-0.025, 0.025) * humanize_t
            v_off = int(round(rng.uniform(-7, 7) * humanize_v))
            phrase_swell = 6 if (1 <= bar_idx % 4 <= 2) else 0
            vel = int(round(base_vel * section.velocity_scale)) + phrase_swell + v_off
            vel = max(35, min(118, vel))

            # Long final phrase note breathes slightly longer
            len_mult = 0.95 if is_phrase_end and slot_idx == len(slots) - 1 else note_len_ratio
            note_dur = max(0.22, dur_b * len_mult)

            events.append(
                {
                    "role": "melody",
                    "instrument": mel_assign["instrument"],
                    "channel": mel_assign["channel"],
                    "pitch": final_pitch,
                    "start_beat": round(max(0.0, bar_start + off_b + t_off), 4),
                    "duration_beats": round(note_dur, 4),
                    "velocity": vel,
                }
            )

    return events
