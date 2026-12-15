"""ScoArt Stage 2: Emotion Input & Music Parameter Mapping package."""

from music_parameters.emotion_input import EmotionState, parse_emotion_input, parse_free_text
from music_parameters.mapping_config import (
    DEFAULT_CONFIG,
    STANDARD_EMOTIONS,
    MappingConfig,
    load_config,
    save_config,
)
from music_parameters.parameter_mapping import (
    map_features_to_music_parameters,
    map_features_with_ai_assistance,
)

__all__ = [
    "DEFAULT_CONFIG",
    "EmotionState",
    "MappingConfig",
    "STANDARD_EMOTIONS",
    "load_config",
    "map_features_to_music_parameters",
    "map_features_with_ai_assistance",
    "parse_emotion_input",
    "parse_free_text",
    "save_config",
]
