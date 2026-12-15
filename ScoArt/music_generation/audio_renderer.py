"""Audio rendering module for ScoArt (Stage 3).

Uses FluidSynth + SoundFont (.sf2) when available, and falls back to a built-in
NumPy multi-timbral stereo synthesizer so WAV export works out-of-the-box on Mac.
"""

from __future__ import annotations

import shutil
import subprocess
import wave
from pathlib import Path
from typing import Any

import numpy as np

from music_generation.instrument import get_instrument_spec


def find_soundfont(soundfont_path: str | Path | None = None) -> Path | None:
    """Locate an explicit or workspace .sf2 SoundFont file if present."""
    if soundfont_path is not None:
        p = Path(soundfont_path)
        return p if p.is_file() else None

    default_dir = Path("assets/instruments")
    if default_dir.is_dir():
        sf2_files = sorted(default_dir.glob("*.sf2"))
        if sf2_files:
            return sf2_files[0]
    return None


def _midi_to_hz(pitch: int) -> float:
    return 440.0 * (2.0 ** ((pitch - 69) / 12.0))


def _adsr_envelope(
    n_samples: int,
    sr: int,
    attack_s: float,
    decay_s: float,
    sustain_level: float,
    release_s: float,
    note_samples: int,
) -> np.ndarray:
    """Generate a smooth ADSR envelope over n_samples (note_samples + release tail)."""
    env = np.zeros(n_samples, dtype=np.float64)
    a_len = max(1, min(note_samples, int(attack_s * sr)))
    d_len = max(0, min(note_samples - a_len, int(decay_s * sr)))
    s_len = max(0, note_samples - a_len - d_len)
    r_len = max(1, n_samples - note_samples)

    idx = 0
    env[idx:idx + a_len] = np.linspace(0.0, 1.0, a_len, endpoint=False)
    idx += a_len

    if d_len > 0:
        env[idx:idx + d_len] = np.linspace(1.0, sustain_level, d_len, endpoint=False)
        idx += d_len

    if s_len > 0:
        env[idx:idx + s_len] = sustain_level
        idx += s_len

    end_level = env[idx - 1] if idx > 0 else sustain_level
    env[idx:idx + r_len] = end_level * np.exp(-5.0 * np.linspace(0.0, 1.0, r_len))
    return env


def _synthesize_drum(
    pitch: int,
    sr: int,
    velocity_norm: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Synthesize kick, snare, hi-hat, ride, or crash percussion audio."""
    if pitch in (35, 36):  # Kick
        dur = 0.24
        t = np.arange(int(dur * sr)) / float(sr)
        freq = 44.0 + 82.0 * np.exp(-32.0 * t)
        phase = 2.0 * np.pi * np.cumsum(freq) / float(sr)
        sig = np.sin(phase) * np.exp(-13.0 * t)
        return sig * velocity_norm * 0.95

    if pitch in (38, 40):  # Snare
        dur = 0.20
        n = int(dur * sr)
        t = np.arange(n) / float(sr)
        body = np.sin(2.0 * np.pi * 185.0 * t) * np.exp(-22.0 * t)
        noise = rng.standard_normal(n)
        high_noise = np.diff(noise, prepend=0.0)
        sig = 0.45 * body + 0.55 * high_noise * np.exp(-18.0 * t)
        return sig * velocity_norm * 0.65

    # Hi-hat / Ride / Crash
    if pitch == 49:
        dur, decay = 0.70, 5.5
    elif pitch == 51:
        dur, decay = 0.32, 11.0
    else:
        dur, decay = 0.08, 38.0

    n = int(dur * sr)
    t = np.arange(n) / float(sr)
    noise = rng.standard_normal(n)
    metallic = np.diff(noise, prepend=0.0)
    metallic = np.diff(metallic, prepend=0.0) * 0.5
    sig = metallic * np.exp(-decay * t)
    return sig * velocity_norm * 0.36


def _synthesize_melodic(
    pitch: int,
    dur_s: float,
    timbre: str,
    velocity_norm: float,
    sr: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Synthesize a pitched note using additive/envelope modeling per instrument timbre."""
    freq = _midi_to_hz(pitch)
    note_samples = max(64, int(dur_s * sr))

    if timbre == "pad":
        rel_s = 0.45
        attack_s, decay_s, sustain = 0.28, 0.25, 0.80
        harmonics = [(1.0, 1.0, 0.0), (2.0, 0.35, 0.5), (3.0, 0.14, 1.0)]
    elif timbre in ("bowed_string", "bowed_low"):
        rel_s = 0.22
        attack_s, decay_s, sustain = 0.075, 0.15, 0.85
        harmonics = (
            [(1.0, 1.0, 0.0), (2.0, 0.52, 0.4), (3.0, 0.28, 0.8), (4.0, 0.12, 1.2)]
            if timbre == "bowed_string"
            else [(1.0, 1.0, 0.0), (2.0, 0.58, 0.3), (3.0, 0.24, 0.8)]
        )
    elif timbre == "flute":
        rel_s = 0.16
        attack_s, decay_s, sustain = 0.055, 0.10, 0.85
        harmonics = [(1.0, 1.0, 0.0), (2.0, 0.22, 0.4), (3.0, 0.06, 0.8)]
    elif timbre == "clarinet":
        rel_s = 0.16
        attack_s, decay_s, sustain = 0.04, 0.12, 0.82
        harmonics = [(1.0, 1.0, 0.0), (2.0, 0.08, 0.4), (3.0, 0.42, 0.6), (5.0, 0.16, 1.0)]
    elif timbre == "plucked":
        rel_s = 0.25
        attack_s, decay_s, sustain = 0.005, min(0.55, dur_s * 0.8), 0.25
        harmonics = [(1.0, 1.0, 0.4), (2.0, 0.45, 1.4), (3.0, 0.22, 2.5), (4.0, 0.10, 3.8)]
    elif timbre == "bass":
        rel_s = 0.16
        attack_s, decay_s, sustain = 0.012, 0.22, 0.55
        harmonics = [(1.0, 1.0, 0.3), (2.0, 0.48, 1.2), (3.0, 0.18, 2.2)]
    elif timbre == "synth":
        rel_s = 0.18
        attack_s, decay_s, sustain = 0.015, 0.18, 0.72
        harmonics = [(1.0, 1.0, 0.0), (2.0, 0.45, 0.6), (3.0, 0.25, 1.2), (4.0, 0.12, 1.8)]
    else:  # piano
        rel_s = 0.28
        attack_s, decay_s, sustain = 0.008, min(0.65, max(0.15, dur_s * 0.75)), 0.30
        harmonics = [(1.0, 1.0, 0.5), (2.0, 0.42, 1.3), (3.0, 0.18, 2.2), (4.0, 0.08, 3.4)]

    rel_samples = int(rel_s * sr)
    n_total = note_samples + rel_samples
    t = np.arange(n_total, dtype=np.float64) / float(sr)

    # Subtle vibrato on sustained strings/flute
    if timbre in ("bowed_string", "bowed_low", "flute"):
        vib_depth = 0.0035 * np.clip((t - 0.08) / 0.15, 0.0, 1.0)
        phase_base = 2.0 * np.pi * freq * (t + vib_depth * np.sin(2.0 * np.pi * 5.2 * t) / (2.0 * np.pi * 5.2))
    else:
        phase_base = 2.0 * np.pi * freq * t

    sig = np.zeros(n_total, dtype=np.float64)
    nyquist = sr * 0.45
    for mult, amp, damp in harmonics:
        if freq * mult >= nyquist:
            continue
        harm_decay = np.exp(-damp * t) if damp > 0.0 else 1.0
        sig += amp * np.sin(mult * phase_base) * harm_decay

    if timbre == "pad":
        # Detuned chorus layer for stereo warmth
        sig = 0.55 * sig + 0.45 * np.sin(1.0022 * phase_base)

    if timbre == "flute":
        breath = rng.standard_normal(n_total) * 0.03 * np.exp(-12.0 * t)
        sig += breath

    env = _adsr_envelope(n_total, sr, attack_s, decay_s, sustain, rel_s, note_samples)
    peak = max(1e-6, float(np.max(np.abs(sig))))
    return (sig / peak) * env * velocity_norm * 0.42


def _apply_stereo_reverb(stereo: np.ndarray, sr: int, wet: float = 0.18) -> np.ndarray:
    """Apply lightweight multi-tap stereo room reverb so phrases blend naturally."""
    out = stereo.copy()
    taps_ms = ((29, 0.45, 0.20), (47, 0.25, 0.42), (73, 0.30, 0.15), (103, 0.15, 0.28))
    for delay_ms, gain_l, gain_r in taps_ms:
        d = int((delay_ms / 1000.0) * sr)
        if d <= 0 or d >= stereo.shape[0]:
            continue
        out[d:, 0] += wet * (gain_l * stereo[:-d, 0] + 0.35 * gain_r * stereo[:-d, 1])
        out[d:, 1] += wet * (gain_r * stereo[:-d, 1] + 0.35 * gain_l * stereo[:-d, 0])
    return out


def synthesize_song_to_wav(
    song_data: dict[str, Any],
    output_wav_path: str | Path,
    sample_rate: int = 44100,
) -> Path:
    """Render song_data directly to a 16-bit stereo WAV file using NumPy synthesis."""
    bpm = float(song_data["bpm"])
    sec_per_beat = 60.0 / max(1.0, bpm)
    events: list[dict[str, Any]] = song_data["events"]
    role_assignments: dict[str, dict[str, Any]] = song_data["role_assignments"]

    max_end_beat = max(
        (float(ev["start_beat"]) + float(ev["duration_beats"]) for ev in events),
        default=float(song_data.get("total_beats", 60.0)),
    )
    tail_sec = 1.6
    total_samples = int((max_end_beat * sec_per_beat + tail_sec) * sample_rate)
    stereo = np.zeros((total_samples, 2), dtype=np.float64)
    rng = np.random.default_rng(42)

    for ev in events:
        role = str(ev["role"])
        assign = role_assignments.get(role)
        inst_name = str(ev["instrument"])
        spec = get_instrument_spec(inst_name)

        timbre = assign["timbre"] if assign else spec.timbre
        vol_scale = assign["volume_scale"] if assign else spec.volume_scale
        pan = float(assign["pan"] if assign else spec.pan)

        vel_norm = (float(ev["velocity"]) / 127.0) * vol_scale
        start_idx = max(0, int(float(ev["start_beat"]) * sec_per_beat * sample_rate))
        dur_s = max(0.05, float(ev["duration_beats"]) * sec_per_beat)

        if spec.is_percussion or timbre == "drums":
            mono = _synthesize_drum(int(ev["pitch"]), sample_rate, vel_norm, rng)
        else:
            mono = _synthesize_melodic(int(ev["pitch"]), dur_s, timbre, vel_norm, sample_rate, rng)

        end_idx = min(total_samples, start_idx + mono.shape[0])
        seg_len = end_idx - start_idx
        if seg_len <= 0:
            continue

        # Equal-power stereo panning
        angle = (pan + 1.0) * (np.pi / 4.0)
        gain_l = float(np.cos(angle))
        gain_r = float(np.sin(angle))

        stereo[start_idx:end_idx, 0] += mono[:seg_len] * gain_l
        stereo[start_idx:end_idx, 1] += mono[:seg_len] * gain_r

    stereo = _apply_stereo_reverb(stereo, sample_rate, wet=0.18)

    # Gentle soft limiting & -1 dBFS normalization
    stereo = np.tanh(stereo * 0.72)
    peak = float(np.max(np.abs(stereo)))
    if peak > 1e-6:
        stereo = stereo * (0.88 / peak)

    # Smooth tail fade-out over last 0.4s
    fade_len = min(total_samples, int(0.4 * sample_rate))
    if fade_len > 0:
        fade = np.linspace(1.0, 0.0, fade_len)[:, None]
        stereo[-fade_len:] *= fade

    pcm16 = np.clip(stereo * 32767.0, -32768.0, 32767.0).astype(np.int16)

    out_path = Path(output_wav_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())

    return out_path


def render_audio(
    song_data: dict[str, Any],
    output_wav_path: str | Path,
    midi_path: str | Path | None = None,
    soundfont_path: str | Path | None = None,
    sample_rate: int = 44100,
) -> dict[str, Any]:
    """Render song_data (or MIDI) to WAV using FluidSynth if available, else NumPy synth."""
    out_wav = Path(output_wav_path)
    out_wav.parent.mkdir(parents=True, exist_ok=True)

    sf2 = find_soundfont(soundfont_path)
    fluidsynth_bin = shutil.which("fluidsynth")

    if fluidsynth_bin and sf2 is not None and midi_path is not None and Path(midi_path).is_file():
        cmd = [
            fluidsynth_bin,
            "-ni",
            "-F",
            str(out_wav),
            "-r",
            str(sample_rate),
            str(sf2),
            str(midi_path),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        backend = "fluidsynth"
    else:
        synthesize_song_to_wav(song_data, out_wav, sample_rate=sample_rate)
        backend = "numpy_synth"

    with wave.open(str(out_wav), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        actual_duration_sec = round(frames / float(max(1, rate)), 2)

    return {
        "wav_path": str(out_wav),
        "backend": backend,
        "soundfont_used": str(sf2) if (backend == "fluidsynth" and sf2) else None,
        "sample_rate": sample_rate,
        "actual_duration_sec": actual_duration_sec,
    }
