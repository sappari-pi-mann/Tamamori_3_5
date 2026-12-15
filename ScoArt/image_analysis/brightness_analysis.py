"""Brightness and saturation analysis module for ScoArt (Stage 1)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def _percentiles(arr: np.ndarray) -> dict[str, float]:
    """Compute standard summary percentiles for a [0, 1] array."""
    vals = np.percentile(arr, [5, 25, 50, 75, 95])
    keys = ("p5", "p25", "p50", "p75", "p95")
    return {k: round(float(v), 4) for k, v in zip(keys, vals)}


def _histogram_8(arr: np.ndarray) -> list[float]:
    """Compute an 8-bin normalized histogram on [0, 1]."""
    hist, _ = np.histogram(arr, bins=8, range=(0.0, 1.0))
    total = float(hist.sum())
    if total == 0:
        return [0.0] * 8
    return [round(float(c) / total, 4) for c in hist]


def analyze_brightness(image_rgb: np.ndarray) -> dict[str, Any]:
    """Analyze brightness, saturation, and tonal/color contrast.

    Args:
        image_rgb: RGB image array of shape (H, W, 3) and dtype uint8.

    Returns:
        Dictionary of brightness and saturation numerical features.
    """
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("image_rgb must have shape (H, W, 3)")

    # Perceptual luminance in [0, 1]
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    saturation = hsv[:, :, 1] / 255.0

    b_pct = _percentiles(gray)
    s_pct = _percentiles(saturation)

    dark_ratio = float(np.mean(gray < 0.33))
    mid_ratio = float(np.mean((gray >= 0.33) & (gray <= 0.66)))
    bright_ratio = float(np.mean(gray > 0.66))

    low_sat_ratio = float(np.mean(saturation < 0.33))
    mid_sat_ratio = float(np.mean((saturation >= 0.33) & (saturation <= 0.66)))
    high_sat_ratio = float(np.mean(saturation > 0.66))

    # Lab chroma for perceptual color contrast
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2Lab).astype(np.float32)
    a_centered = lab[:, :, 1] - 128.0
    b_centered = lab[:, :, 2] - 128.0
    chroma = np.hypot(a_centered, b_centered) / 181.0

    return {
        "mean_brightness": round(float(gray.mean()), 4),
        "std_brightness": round(float(gray.std()), 4),
        "brightness_percentiles": b_pct,
        "brightness_histogram": _histogram_8(gray),
        "brightness_zones": {
            "dark": round(dark_ratio, 4),
            "mid": round(mid_ratio, 4),
            "bright": round(bright_ratio, 4),
        },
        "mean_saturation": round(float(saturation.mean()), 4),
        "std_saturation": round(float(saturation.std()), 4),
        "saturation_percentiles": s_pct,
        "saturation_histogram": _histogram_8(saturation),
        "saturation_zones": {
            "low": round(low_sat_ratio, 4),
            "mid": round(mid_sat_ratio, 4),
            "high": round(high_sat_ratio, 4),
        },
        "dynamic_range": round(b_pct["p95"] - b_pct["p5"], 4),
        "rms_contrast": round(float(gray.std()), 4),
        "chroma_mean": round(float(chroma.mean()), 4),
        "chroma_std": round(float(chroma.std()), 4),
    }
