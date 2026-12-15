"""Configurable mapping weights, presets, and musical catalogs for ScoArt (Stage 2).

All conversion coefficients and hypotheses are centralized here so they can be
adjusted, overridden, or serialized for experiments without modifying mapping logic.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# Standard emotions listed in ScoArt_仕様書.md Section 7
STANDARD_EMOTIONS: tuple[str, ...] = (
    "嬉しい",
    "悲しい",
    "寂しい",
    "楽しい",
    "怒り",
    "安心",
    "不安",
    "懐かしい",
    "幸福",
    "緊張",
)

# Emotion vectors: valence [-1, 1], arousal [-1, 1], tension [0, 1], warmth [-1, 1]
DEFAULT_EMOTION_PROFILES: dict[str, dict[str, float]] = {
    "嬉しい": {"valence": 0.80, "arousal": 0.55, "tension": 0.15, "warmth": 0.70},
    "悲しい": {"valence": -0.75, "arousal": -0.45, "tension": 0.45, "warmth": -0.35},
    "寂しい": {"valence": -0.60, "arousal": -0.65, "tension": 0.35, "warmth": -0.50},
    "楽しい": {"valence": 0.85, "arousal": 0.75, "tension": 0.20, "warmth": 0.75},
    "怒り": {"valence": -0.70, "arousal": 0.85, "tension": 0.90, "warmth": 0.30},
    "安心": {"valence": 0.65, "arousal": -0.45, "tension": 0.05, "warmth": 0.65},
    "不安": {"valence": -0.55, "arousal": 0.40, "tension": 0.80, "warmth": -0.30},
    "懐かしい": {"valence": 0.20, "arousal": -0.30, "tension": 0.30, "warmth": 0.55},
    "幸福": {"valence": 0.95, "arousal": 0.30, "tension": 0.05, "warmth": 0.85},
    "緊張": {"valence": -0.35, "arousal": 0.70, "tension": 0.95, "warmth": -0.15},
}

# Rule-based keyword dictionary for free-text emotion parsing (no AI API)
DEFAULT_FREE_TEXT_KEYWORDS: dict[str, str] = {
    # Japanese
    "嬉し": "嬉しい",
    "うれし": "嬉しい",
    "喜び": "嬉しい",
    "悲し": "悲しい",
    "かなし": "悲しい",
    "泣": "悲しい",
    "切な": "寂しい",
    "せつな": "寂しい",
    "寂し": "寂しい",
    "さみし": "寂しい",
    "孤独": "寂しい",
    "楽し": "楽しい",
    "たのし": "楽しい",
    "わくわく": "楽しい",
    "怒": "怒り",
    "いかり": "怒り",
    "激し": "怒り",
    "安心": "安心",
    "穏やか": "安心",
    "おだやか": "安心",
    "落ち着": "安心",
    "やすらぎ": "安心",
    "ほっと": "安心",
    "不安": "不安",
    "怖": "不安",
    "こわ": "不安",
    "迷": "不安",
    "懐かし": "懐かしい",
    "なつかし": "懐かしい",
    "思い出": "懐かしい",
    "ノスタルジ": "懐かしい",
    "幸福": "幸福",
    "幸せ": "幸福",
    "しあわせ": "幸福",
    "満たさ": "幸福",
    "緊張": "緊張",
    "張り詰": "緊張",
    "ドキドキ": "緊張",
    "焦": "緊張",
    # English
    "happy": "嬉しい",
    "joy": "楽しい",
    "fun": "楽しい",
    "excited": "楽しい",
    "sad": "悲しい",
    "sorrow": "悲しい",
    "melancholy": "悲しい",
    "lonely": "寂しい",
    "alone": "寂しい",
    "angry": "怒り",
    "rage": "怒り",
    "calm": "安心",
    "peaceful": "安心",
    "safe": "安心",
    "anxious": "不安",
    "nervous": "不安",
    "fear": "不安",
    "nostalgic": "懐かしい",
    "bliss": "幸福",
    "tense": "緊張",
}

DEFAULT_SCALE_CATALOG: dict[str, list[int]] = {
    "major": [0, 2, 4, 5, 7, 9, 11],
    "lydian": [0, 2, 4, 6, 7, 9, 11],
    "mixolydian": [0, 2, 4, 5, 7, 9, 10],
    "dorian": [0, 2, 3, 5, 7, 9, 10],
    "natural_minor": [0, 2, 3, 5, 7, 8, 10],
    "harmonic_minor": [0, 2, 3, 5, 7, 8, 11],
    "pentatonic_major": [0, 2, 4, 7, 9],
    "pentatonic_minor": [0, 3, 5, 7, 10],
}

DEFAULT_CHORD_PROGRESSIONS: dict[str, list[list[str]]] = {
    "bright_stable": [
        ["I", "V", "vi", "IV"],
        ["I", "IV", "V", "I"],
        ["I", "iii", "IV", "V"],
    ],
    "warm_nostalgic": [
        ["IVmaj7", "V7", "iii7", "vi7"],
        ["I", "iii", "vi", "IV"],
        ["IM7", "vi7", "ii7", "V7"],
    ],
    "bittersweet_divergent": [
        ["IVmaj7", "V", "vi", "iii7"],
        ["I", "V/vii", "vi7", "IVm"],
        ["i7", "IV7", "bVII", "V7sus4"],
    ],
    "calm_melancholic": [
        ["vi", "IV", "I", "V"],
        ["i", "bVI", "bIII", "bVII"],
        ["i7", "iv7", "bVI", "V7"],
    ],
    "tense_dramatic": [
        ["i", "bII", "V7", "i"],
        ["i", "iv", "bVI", "V7alt"],
        ["i(add9)", "bVI", "iv7", "V7sus4"],
    ],
}

KEYS_CIRCLE: tuple[str, ...] = (
    "C", "G", "D", "A", "E", "B", "F#", "Db", "Ab", "Eb", "Bb", "F"
)


@dataclass
class MappingConfig:
    """Tunable configuration for Stage 2 image-to-music parameter conversion."""

    # Duration
    default_duration_sec: int = 60

    # BPM bounds and multi-feature weights
    min_bpm: int = 52
    max_bpm: int = 240
    base_bpm: float = 140.0
    bpm_weights: dict[str, float] = field(
        default_factory=lambda: {
            "emotion_arousal": 28.0,
            "visual_density": 14.0,
            "edge_density": 12.0,
            "saturation": 10.0,
            "brightness": 8.0,
            "line_intersection": 8.0,
            "straight_vs_curve": 4.0,
        }
    )

    # Integration balance between image features and user emotion
    image_valence_weight: float = 0.40
    emotion_valence_weight: float = 0.60

    image_arousal_weight: float = 0.45
    emotion_arousal_weight: float = 0.55

    image_tension_weight: float = 0.35
    emotion_tension_weight: float = 0.45
    divergence_tension_weight: float = 0.35

    # Sub-weights for computing image-derived valence [-1, 1]
    image_valence_subweights: dict[str, float] = field(
        default_factory=lambda: {
            "brightness": 0.40,
            "warm_cool_diff": 0.25,
            "saturation": 0.20,
            "balance_score": 0.15,
        }
    )

    # Sub-weights for computing image-derived arousal [-1, 1]
    image_arousal_subweights: dict[str, float] = field(
        default_factory=lambda: {
            "visual_density": 0.30,
            "edge_density": 0.25,
            "saturation": 0.20,
            "rms_contrast": 0.15,
            "line_intersection": 0.10,
        }
    )

    # Sub-weights for computing image-derived tension [0, 1]
    image_tension_subweights: dict[str, float] = field(
        default_factory=lambda: {
            "line_irregularity": 0.30,
            "color_contrast": 0.25,
            "edge_strength": 0.25,
            "imbalance": 0.20,
        }
    )

    # Divergence threshold: |image_valence - emotion_valence| above this triggers contrast handling
    divergence_threshold: float = 0.55

    # Emotion profiles & keywords
    emotion_profiles: dict[str, dict[str, float]] = field(
        default_factory=lambda: {k: dict(v) for k, v in DEFAULT_EMOTION_PROFILES.items()}
    )
    free_text_keywords: dict[str, str] = field(
        default_factory=lambda: dict(DEFAULT_FREE_TEXT_KEYWORDS)
    )

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MappingConfig:
        """Create a MappingConfig from a dictionary, merging with defaults."""
        default = cls()
        merged = default.to_dict()
        for key, value in data.items():
            if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
                merged[key] = {**merged[key], **value}
            elif key in merged:
                merged[key] = value
        return cls(**merged)


DEFAULT_CONFIG = MappingConfig()


def save_config(config: MappingConfig, path: str | Path) -> Path:
    """Save a MappingConfig to a JSON file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(config.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def load_config(path: str | Path) -> MappingConfig:
    """Load a MappingConfig from a JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return MappingConfig.from_dict(data)
