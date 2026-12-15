"""Rhythm pattern and drum groove generation module for ScoArt (Stage 3)."""

from __future__ import annotations

import random
from typing import Any

from music_generation.arrangement import get_section_for_bar

# Standard General MIDI percussion pitches (Channel 9)
GM_KICK = 36
GM_SNARE = 38
GM_CLOSED_HH = 42
GM_PEDAL_HH = 44
GM_RIDE = 51
GM_CRASH = 49


def generate_rhythm_track(
    music_params: dict[str, Any],
    arrangement: dict[str, Any],
    role_assignments: dict[str, dict[str, Any]],
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Generate percussion events aligned to section energy, time signature, and syncopation."""
    rhythm_assign = role_assignments.get("rhythm")
    if not rhythm_assign:
        return []

    rhythm_cfg = music_params.get("Rhythm", {})
    density = float(rhythm_cfg.get("density", 0.5))
    syncopation = float(rhythm_cfg.get("syncopation", 0.25))
    groove = str(rhythm_cfg.get("groove", "straight"))

    dyn_cfg = music_params.get("Dynamics", {})
    base_vel = int(dyn_cfg.get("velocity_mean", 76))
    art_cfg = music_params.get("Articulation", {})
    humanize_t = float(art_cfg.get("humanize_timing", 0.15))
    humanize_v = float(art_cfg.get("humanize_velocity", 0.2))

    beats_per_bar = float(arrangement["beats_per_bar"])
    total_bars = int(arrangement["total_bars"])
    sections = arrangement["sections"]

    events: list[dict[str, Any]] = []
    inst_name = rhythm_assign["instrument"]
    channel = rhythm_assign["channel"]
    is_soft = inst_name == "drums_soft"

    for bar_idx in range(total_bars):
        section = get_section_for_bar(sections, bar_idx)
        if "rhythm" not in section.active_roles:
            continue

        bar_start = bar_idx * beats_per_bar
        sec_vel = int(round(base_vel * section.velocity_scale * (0.72 if is_soft else 0.92)))
        eff_density = density * section.density_scale

        # Section entrance crash cymbal on start of climax
        if section.name == "climax" and bar_idx == section.start_bar and not is_soft:
            events.append(
                {
                    "role": "rhythm",
                    "instrument": inst_name,
                    "channel": channel,
                    "pitch": GM_CRASH,
                    "start_beat": round(bar_start, 4),
                    "duration_beats": 1.5,
                    "velocity": max(40, min(110, sec_vel + 8)),
                }
            )

        # Kick & Snare skeleton
        if beats_per_bar >= 4.0:
            kick_beats = [0.0]
            if eff_density > 0.45:
                kick_beats.append(2.0 if syncopation < 0.5 else 2.5)
            if section.name == "climax" and eff_density > 0.65:
                kick_beats.append(1.5 if syncopation > 0.4 else 3.25)

            snare_beats = [1.0, 3.0] if not is_soft else [2.0]
            if syncopation > 0.6 and section.name == "climax":
                snare_beats.append(3.75)
        else:
            # 3/4 or 6/8 waltz / flowing pulse
            kick_beats = [0.0]
            snare_beats = [1.0, 2.0] if groove == "flowing" and eff_density > 0.4 else [1.5]

        for kb in kick_beats:
            if kb < beats_per_bar:
                t_off = rng.uniform(-0.015, 0.015) * humanize_t
                v_off = int(round(rng.uniform(-5, 5) * humanize_v))
                events.append(
                    {
                        "role": "rhythm",
                        "instrument": inst_name,
                        "channel": channel,
                        "pitch": GM_KICK,
                        "start_beat": round(max(0.0, bar_start + kb + t_off), 4),
                        "duration_beats": 0.35,
                        "velocity": max(35, min(118, sec_vel + 6 + v_off)),
                    }
                )

        for sb in snare_beats:
            if sb < beats_per_bar:
                t_off = rng.uniform(-0.018, 0.018) * humanize_t
                v_off = int(round(rng.uniform(-6, 6) * humanize_v))
                events.append(
                    {
                        "role": "rhythm",
                        "instrument": inst_name,
                        "channel": channel,
                        "pitch": GM_SNARE,
                        "start_beat": round(max(0.0, bar_start + sb + t_off), 4),
                        "duration_beats": 0.30,
                        "velocity": max(30, min(115, sec_vel - 4 + v_off)),
                    }
                )

        # Hi-hat / Ride subdivision
        hh_pitch = GM_RIDE if section.name == "climax" else (GM_PEDAL_HH if is_soft else GM_CLOSED_HH)
        step = 0.5 if eff_density >= 0.45 else 1.0
        pos = 0.0
        idx = 0
        while pos < beats_per_bar - 1e-4:
            # Swing offset on off-beats when groove is swing
            swing_off = 0.12 if (groove == "swing" and step == 0.5 and idx % 2 == 1) else 0.0
            t_off = rng.uniform(-0.012, 0.012) * humanize_t
            accent = 6 if idx % 2 == 0 else -8
            v_off = int(round(rng.uniform(-4, 4) * humanize_v))
            events.append(
                {
                    "role": "rhythm",
                    "instrument": inst_name,
                    "channel": channel,
                    "pitch": hh_pitch,
                    "start_beat": round(max(0.0, bar_start + pos + swing_off + t_off), 4),
                    "duration_beats": 0.20,
                    "velocity": max(24, min(105, int(sec_vel * 0.72) + accent + v_off)),
                }
            )
            pos += step
            idx += 1

    return events
