"""Song form and multi-section arrangement module for ScoArt (Stage 3)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SectionSpec:
    """Musical configuration for one structural section of the song."""

    name: str  # "intro", "development", "climax", "outro"
    start_bar: int
    end_bar: int  # exclusive
    active_roles: tuple[str, ...]
    velocity_scale: float
    density_scale: float
    dissonance_scale: float
    register_shift: int  # semitones (0 or +12 for climax lift)


def get_beats_per_bar(time_signature: str) -> float:
    """Return quarter-note beats per bar for supported time signatures."""
    if time_signature == "3/4":
        return 3.0
    if time_signature == "6/8":
        return 3.0  # 6 eighth notes = 3 quarter-note beats
    return 4.0


def build_arrangement(music_params: dict[str, Any]) -> dict[str, Any]:
    """Build a structured ~1-minute arrangement (intro, development, climax, outro)."""
    bpm = int(music_params.get("BPM", 92))
    duration_target = float(music_params.get("Duration", 60))
    time_sig = str(music_params.get("Rhythm", {}).get("time_signature", "4/4"))
    beats_per_bar = get_beats_per_bar(time_sig)

    total_beats_target = duration_target * (bpm / 60.0)
    total_bars = max(8, int(round(total_beats_target / beats_per_bar)))

    # Keep total bars aligned cleanly to musical phrasing (even number >= 8)
    if total_bars % 2 != 0:
        total_bars += 1

    # Allocate bars across Intro (~18%), Development (~32%), Climax (~32%), Outro (~18%)
    intro_bars = max(2, int(round(total_bars * 0.18)))
    outro_bars = max(2, int(round(total_bars * 0.18)))
    remaining = total_bars - intro_bars - outro_bars
    dev_bars = max(2, remaining // 2)
    climax_bars = max(2, remaining - dev_bars)

    # Adjust to match total_bars exactly
    total_bars = intro_bars + dev_bars + climax_bars + outro_bars
    actual_duration_sec = round((total_bars * beats_per_bar) * 60.0 / float(bpm), 2)

    inst_params = music_params.get("Instrument", {})
    has_rhythm = str(inst_params.get("rhythm", "none")) != "none"

    dev_roles = ["melody", "harmony", "bass", "pad"] + (["rhythm"] if has_rhythm else [])
    climax_roles = ["melody", "harmony", "bass", "pad"] + (["rhythm"] if has_rhythm else [])

    b0 = 0
    b1 = b0 + intro_bars
    b2 = b1 + dev_bars
    b3 = b2 + climax_bars
    b4 = b3 + outro_bars

    sections = [
        SectionSpec(
            name="intro",
            start_bar=b0,
            end_bar=b1,
            active_roles=("harmony", "pad", "melody") if intro_bars >= 4 else ("harmony", "pad"),
            velocity_scale=0.70,
            density_scale=0.55,
            dissonance_scale=0.40,
            register_shift=0,
        ),
        SectionSpec(
            name="development",
            start_bar=b1,
            end_bar=b2,
            active_roles=tuple(dev_roles),
            velocity_scale=0.88,
            density_scale=0.85,
            dissonance_scale=0.85,
            register_shift=0,
        ),
        SectionSpec(
            name="climax",
            start_bar=b2,
            end_bar=b3,
            active_roles=tuple(climax_roles),
            velocity_scale=1.06,
            density_scale=1.10,
            dissonance_scale=1.15,
            register_shift=12 if bpm >= 80 else 0,
        ),
        SectionSpec(
            name="outro",
            start_bar=b3,
            end_bar=b4,
            active_roles=("melody", "harmony", "bass", "pad"),
            velocity_scale=0.66,
            density_scale=0.50,
            dissonance_scale=0.20,  # Resolve tension toward stable ending
            register_shift=0,
        ),
    ]

    return {
        "bpm": bpm,
        "time_signature": time_sig,
        "beats_per_bar": beats_per_bar,
        "total_bars": total_bars,
        "total_beats": total_bars * beats_per_bar,
        "target_duration_sec": duration_target,
        "estimated_duration_sec": actual_duration_sec,
        "sections": sections,
    }


def get_section_for_bar(sections: list[SectionSpec], bar_idx: int) -> SectionSpec:
    """Return the SectionSpec containing bar_idx."""
    for sec in sections:
        if sec.start_bar <= bar_idx < sec.end_bar:
            return sec
    return sections[-1]
