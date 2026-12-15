"""Instrument definitions, playable ranges, and role allocation for ScoArt (Stage 3)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class InstrumentSpec:
    """Musical and synthesis metadata for an instrument."""

    name: str
    gm_program: int
    min_midi: int
    max_midi: int
    timbre: str
    pan: float  # -1.0 (left) to +1.0 (right)
    volume_scale: float
    is_percussion: bool = False


INSTRUMENT_CATALOG: dict[str, InstrumentSpec] = {
    "piano": InstrumentSpec(
        name="piano",
        gm_program=0,
        min_midi=21,
        max_midi=108,
        timbre="piano",
        pan=0.05,
        volume_scale=1.0,
    ),
    "violin": InstrumentSpec(
        name="violin",
        gm_program=40,
        min_midi=55,  # G3
        max_midi=96,  # C7
        timbre="bowed_string",
        pan=0.18,
        volume_scale=0.92,
    ),
    "cello": InstrumentSpec(
        name="cello",
        gm_program=42,
        min_midi=36,  # C2
        max_midi=76,  # E5
        timbre="bowed_low",
        pan=-0.22,
        volume_scale=0.95,
    ),
    "flute": InstrumentSpec(
        name="flute",
        gm_program=73,
        min_midi=60,  # C4
        max_midi=96,  # C7
        timbre="flute",
        pan=0.15,
        volume_scale=0.88,
    ),
    "clarinet": InstrumentSpec(
        name="clarinet",
        gm_program=71,
        min_midi=50,  # D3
        max_midi=89,  # F6
        timbre="clarinet",
        pan=-0.12,
        volume_scale=0.90,
    ),
    "guitar": InstrumentSpec(
        name="guitar",
        gm_program=24,
        min_midi=40,  # E2
        max_midi=83,  # B5
        timbre="plucked",
        pan=-0.28,
        volume_scale=0.88,
    ),
    "bass": InstrumentSpec(
        name="bass",
        gm_program=32,
        min_midi=28,  # E1
        max_midi=60,  # C4
        timbre="bass",
        pan=0.0,
        volume_scale=0.95,
    ),
    "synth": InstrumentSpec(
        name="synth",
        gm_program=81,
        min_midi=36,
        max_midi=96,
        timbre="synth",
        pan=0.10,
        volume_scale=0.85,
    ),
    "pad": InstrumentSpec(
        name="pad",
        gm_program=89,
        min_midi=48,
        max_midi=84,
        timbre="pad",
        pan=0.0,
        volume_scale=0.62,
    ),
    "drums": InstrumentSpec(
        name="drums",
        gm_program=0,
        min_midi=35,
        max_midi=59,
        timbre="drums",
        pan=0.0,
        volume_scale=0.90,
        is_percussion=True,
    ),
    "drums_soft": InstrumentSpec(
        name="drums_soft",
        gm_program=0,
        min_midi=35,
        max_midi=59,
        timbre="drums",
        pan=0.0,
        volume_scale=0.62,
        is_percussion=True,
    ),
}

ROLE_VOLUME_MULTIPLIER: dict[str, float] = {
    "melody": 1.00,
    "harmony": 0.72,
    "bass": 0.85,
    "rhythm": 0.78,
    "pad": 0.52,
}

ROLE_PAN_OVERRIDE: dict[str, float] = {
    "melody": 0.12,
    "harmony": -0.24,
    "bass": 0.0,
    "rhythm": 0.04,
    "pad": 0.0,
}


def get_instrument_spec(name: str) -> InstrumentSpec:
    """Look up an InstrumentSpec, defaulting safely to piano."""
    return INSTRUMENT_CATALOG.get(name, INSTRUMENT_CATALOG["piano"])


def clamp_to_instrument_range(
    pitch: int,
    instrument_name: str,
    preferred_range: tuple[int, int] | None = None,
) -> int:
    """Shift pitch by octaves to fit inside both the instrument and preferred ranges."""
    spec = get_instrument_spec(instrument_name)
    low = spec.min_midi
    high = spec.max_midi
    if preferred_range is not None:
        pref_low, pref_high = preferred_range
        if pref_high - pref_low >= 12:
            low = max(low, pref_low)
            high = min(high, pref_high)
    if low > high:
        low, high = spec.min_midi, spec.max_midi

    p = int(pitch)
    while p < low:
        p += 12
    while p > high:
        p -= 12
    return max(spec.min_midi, min(spec.max_midi, p))


def resolve_role_assignments(instrument_params: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Assign distinct MIDI channels, GM programs, and mix balances per active role."""
    roles_order = ("melody", "harmony", "bass", "rhythm", "pad")
    melodic_channels = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11]
    chan_cursor = 0

    assignments: dict[str, dict[str, Any]] = {}
    used_melodic_names: set[str] = set()

    for role in roles_order:
        inst_name = str(instrument_params.get(role, "none"))
        if inst_name == "none" or not inst_name:
            continue

        # Ensure non-percussion roles don't unintentionally duplicate the melody instrument
        if role == "harmony" and inst_name in used_melodic_names:
            inst_name = "guitar" if inst_name != "guitar" else "piano"
        if role == "bass" and inst_name in used_melodic_names:
            inst_name = "bass"

        spec = get_instrument_spec(inst_name)
        if spec.is_percussion:
            channel = 9  # Standard GM percussion channel
        else:
            used_melodic_names.add(spec.name)
            channel = melodic_channels[chan_cursor % len(melodic_channels)]
            chan_cursor += 1

        assignments[role] = {
            "role": role,
            "instrument": spec.name,
            "gm_program": spec.gm_program,
            "channel": channel,
            "timbre": spec.timbre,
            "pan": ROLE_PAN_OVERRIDE.get(role, spec.pan),
            "volume_scale": spec.volume_scale * ROLE_VOLUME_MULTIPLIER.get(role, 0.8),
            "is_percussion": spec.is_percussion,
        }

    return assignments
