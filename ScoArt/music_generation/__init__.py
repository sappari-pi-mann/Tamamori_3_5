"""ScoArt Stage 3: Music Generation package."""

from music_generation.arrangement import SectionSpec, build_arrangement
from music_generation.audio_renderer import find_soundfont, render_audio, synthesize_song_to_wav
from music_generation.generator import export_midi, generate_music, generate_song_data
from music_generation.instrument import (
    INSTRUMENT_CATALOG,
    InstrumentSpec,
    clamp_to_instrument_range,
    get_instrument_spec,
    resolve_role_assignments,
)

__all__ = [
    "INSTRUMENT_CATALOG",
    "InstrumentSpec",
    "SectionSpec",
    "build_arrangement",
    "clamp_to_instrument_range",
    "export_midi",
    "find_soundfont",
    "generate_music",
    "generate_song_data",
    "get_instrument_spec",
    "render_audio",
    "resolve_role_assignments",
    "synthesize_song_to_wav",
]
