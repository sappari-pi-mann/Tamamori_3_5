"""Rule-based user emotion input and parsing module for ScoArt (Stage 2).

Handles single emotions, multiple weighted emotions, and free-text descriptions
without any external AI API.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from music_parameters.mapping_config import DEFAULT_CONFIG, MappingConfig


@dataclass
class EmotionState:
    """Normalized representation of the user's emotional input."""

    emotions: dict[str, float]
    free_text: str
    detected_from_text: list[str]
    valence: float
    arousal: float
    tension: float
    warmth: float
    intensity: float
    is_mixed: bool

    def to_dict(self) -> dict[str, Any]:
        """Convert to a plain JSON-serializable dictionary."""
        return asdict(self)


def parse_free_text(
    free_text: str,
    config: MappingConfig = DEFAULT_CONFIG,
) -> list[str]:
    """Extract emotion labels from free-form text using rule-based keyword matching."""
    if not free_text or not free_text.strip():
        return []

    lowered = free_text.strip().lower()
    matched: list[str] = []
    for keyword, emotion in config.free_text_keywords.items():
        if keyword.lower() in lowered and emotion in config.emotion_profiles:
            if emotion not in matched:
                matched.append(emotion)
    return matched


def parse_emotion_input(
    emotions: str | list[str] | dict[str, float] | None = None,
    free_text: str = "",
    config: MappingConfig = DEFAULT_CONFIG,
) -> EmotionState:
    """Parse and combine explicit emotion selections and/or free-text input.

    Args:
        emotions: A single emotion name, a list of emotion names, or a mapping
            of emotion names to positive weights.
        free_text: Optional free-form text from the user.
        config: MappingConfig containing emotion_profiles and free_text_keywords.

    Returns:
        Normalized EmotionState ready for Stage 2 parameter mapping.
    """
    raw_weights: dict[str, float] = {}

    if isinstance(emotions, str):
        name = emotions.strip()
        if name in config.emotion_profiles:
            raw_weights[name] = 1.0
        elif name:
            # Also try keyword matching on unknown string
            for em in parse_free_text(name, config=config):
                raw_weights[em] = raw_weights.get(em, 0.0) + 1.0
    elif isinstance(emotions, list):
        for item in emotions:
            name = str(item).strip()
            if name in config.emotion_profiles:
                raw_weights[name] = raw_weights.get(name, 0.0) + 1.0
    elif isinstance(emotions, dict):
        for k, v in emotions.items():
            name = str(k).strip()
            weight = max(0.0, float(v))
            if weight > 0.0 and name in config.emotion_profiles:
                raw_weights[name] = raw_weights.get(name, 0.0) + weight

    detected_from_text = parse_free_text(free_text, config=config)
    text_weight = 0.7 if raw_weights else 1.0
    for em in detected_from_text:
        raw_weights[em] = raw_weights.get(em, 0.0) + text_weight

    if not raw_weights:
        return EmotionState(
            emotions={},
            free_text=free_text,
            detected_from_text=[],
            valence=0.0,
            arousal=0.0,
            tension=0.2,
            warmth=0.0,
            intensity=0.0,
            is_mixed=False,
        )

    total_w = sum(raw_weights.values())
    norm_weights = {k: round(v / total_w, 4) for k, v in raw_weights.items()}

    valence = 0.0
    arousal = 0.0
    tension = 0.0
    warmth = 0.0
    for em, w in norm_weights.items():
        prof = config.emotion_profiles[em]
        valence += w * prof["valence"]
        arousal += w * prof["arousal"]
        tension += w * prof["tension"]
        warmth += w * prof["warmth"]

    is_mixed = len(norm_weights) >= 2
    # Mixed conflicting emotions slightly increase emotional tension/complexity
    if is_mixed:
        valences = [config.emotion_profiles[em]["valence"] for em in norm_weights]
        if max(valences) - min(valences) > 0.8:
            tension = min(1.0, tension + 0.15)

    return EmotionState(
        emotions=norm_weights,
        free_text=free_text,
        detected_from_text=detected_from_text,
        valence=round(max(-1.0, min(1.0, valence)), 4),
        arousal=round(max(-1.0, min(1.0, arousal)), 4),
        tension=round(max(0.0, min(1.0, tension)), 4),
        warmth=round(max(-1.0, min(1.0, warmth)), 4),
        intensity=1.0,
        is_mixed=is_mixed,
    )
