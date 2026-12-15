"""Main music generation orchestrator and MIDI exporter for ScoArt (Stage 3)."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from midiutil import MIDIFile

from music_generation.arrangement import build_arrangement
from music_generation.audio_renderer import render_audio
from music_generation.harmony import generate_harmony_and_bass
from music_generation.instrument import resolve_role_assignments
from music_generation.melody import generate_melody_track
from music_generation.rhythm import generate_rhythm_track


def generate_song_data(
    music_params: dict[str, Any],
    seed: int | None = 42,
) -> dict[str, Any]:
    """Generate full multi-track musical event data from Stage 2 music_params."""
    rng = random.Random(seed)
    arrangement = build_arrangement(music_params)
    role_assignments = resolve_role_assignments(music_params.get("Instrument", {}))

    harmony_out = generate_harmony_and_bass(
        music_params=music_params,
        arrangement=arrangement,
        role_assignments=role_assignments,
        rng=rng,
    )
    rhythm_events = generate_rhythm_track(
        music_params=music_params,
        arrangement=arrangement,
        role_assignments=role_assignments,
        rng=rng,
    )
    melody_events = generate_melody_track(
        music_params=music_params,
        arrangement=arrangement,
        chord_timeline=harmony_out["chord_timeline"],
        role_assignments=role_assignments,
        rng=rng,
    )

    all_events = (
        melody_events
        + harmony_out["harmony_events"]
        + harmony_out["bass_events"]
        + rhythm_events
        + harmony_out["pad_events"]
    )
    all_events.sort(key=lambda e: (e["start_beat"], e["channel"], e["pitch"]))

    return {
        "bpm": arrangement["bpm"],
        "key": music_params.get("Key", "C"),
        "scale": music_params.get("Scale", "major"),
        "time_signature": arrangement["time_signature"],
        "beats_per_bar": arrangement["beats_per_bar"],
        "total_bars": arrangement["total_bars"],
        "total_beats": arrangement["total_beats"],
        "estimated_duration_sec": arrangement["estimated_duration_sec"],
        "sections": [
            {
                "name": s.name,
                "start_bar": s.start_bar,
                "end_bar": s.end_bar,
                "active_roles": list(s.active_roles),
                "velocity_scale": s.velocity_scale,
            }
            for s in arrangement["sections"]
        ],
        "role_assignments": role_assignments,
        "chord_timeline": harmony_out["chord_timeline"],
        "events": all_events,
    }


def export_midi(song_data: dict[str, Any], output_midi_path: str | Path) -> Path:
    """Export song_data to a multi-track Standard MIDI File (.mid)."""
    role_assignments: dict[str, dict[str, Any]] = song_data["role_assignments"]
    active_roles = list(role_assignments.keys())
    num_tracks = max(1, len(active_roles))

    midi = MIDIFile(numTracks=num_tracks, deinterleave=False)
    bpm = int(song_data["bpm"])

    role_to_track: dict[str, int] = {}
    for track_idx, role in enumerate(active_roles):
        role_to_track[role] = track_idx
        assign = role_assignments[role]
        midi.addTrackName(track_idx, 0, f"{role}:{assign['instrument']}")
        midi.addTempo(track_idx, 0, bpm)
        if not assign["is_percussion"]:
            midi.addProgramChange(track_idx, assign["channel"], 0, assign["gm_program"])

    for ev in song_data["events"]:
        role = ev["role"]
        track_idx = role_to_track.get(role, 0)
        midi.addNote(
            track=track_idx,
            channel=int(ev["channel"]),
            pitch=int(ev["pitch"]),
            time=max(0.0, float(ev["start_beat"])),
            duration=max(0.1, float(ev["duration_beats"])),
            volume=max(1, min(127, int(ev["velocity"]))),
        )

    out_path = Path(output_midi_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        midi.writeFile(f)

    return out_path


def generate_music(
    music_params: dict[str, Any],
    output_dir: str | Path = "assets/generated",
    basename: str = "scoart_output",
    seed: int | None = 42,
    soundfont_path: str | Path | None = None,
) -> dict[str, Any]:
    """Generate MIDI and playable WAV files from Stage 2 music parameters."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    song_data = generate_song_data(music_params, seed=seed)
    midi_path = export_midi(song_data, out_dir / f"{basename}.mid")
    render_info = render_audio(
        song_data=song_data,
        output_wav_path=out_dir / f"{basename}.wav",
        midi_path=midi_path,
        soundfont_path=soundfont_path,
    )

    return {
        "midi_path": str(midi_path),
        "wav_path": render_info["wav_path"],
        "render_backend": render_info["backend"],
        "soundfont_used": render_info["soundfont_used"],
        "actual_duration_sec": render_info["actual_duration_sec"],
        "estimated_duration_sec": song_data["estimated_duration_sec"],
        "bpm": song_data["bpm"],
        "key": song_data["key"],
        "scale": song_data["scale"],
        "sections": song_data["sections"],
        "event_count": len(song_data["events"]),
        "song_data": song_data,
    }


def main() -> None:
    """CLI entrypoint: Image -> Stage 1 -> Stage 2 -> Stage 3 (MIDI + WAV)."""
    from image_analysis import extract_features
    from music_parameters import map_features_to_music_parameters

    parser = argparse.ArgumentParser(description="ScoArt Stage 1-3 End-to-End Music Generator CLI")
    parser.add_argument("image_path", help="Path to input image")
    parser.add_argument("--emotion", nargs="*", default=None, help="Emotion labels (e.g. 嬉しい 懐かしい)")
    parser.add_argument("--text", default="", help="Free-form emotion text")
    parser.add_argument("--out-dir", default="assets/generated", help="Output directory")
    parser.add_argument("--name", default="scoart_output", help="Output base filename")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--soundfont", default=None, help="Optional path to .sf2 SoundFont file")
    args = parser.parse_args()

    features = extract_features(args.image_path)
    params = map_features_to_music_parameters(
        features,
        emotions=args.emotion,
        free_text=args.text,
    )
    result = generate_music(
        params,
        output_dir=args.out_dir,
        basename=args.name,
        seed=args.seed,
        soundfont_path=args.soundfont,
    )

    summary = {k: v for k, v in result.items() if k != "song_data"}
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
