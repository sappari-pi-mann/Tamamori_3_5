"""Color analysis module for ScoArt (Stage 1).

Extracts objective color features from an RGB image without assigning fixed
emotional meanings.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def _classify_hsv_pixels(h_deg: np.ndarray, s: np.ndarray, v: np.ndarray) -> dict[str, float]:
    """Classify pixels into objective color buckets in HSV space."""
    total = float(h_deg.size)
    if total == 0:
        return {}

    black = v < 0.15
    white = (~black) & (v > 0.85) & (s < 0.15)
    gray = (~black) & (~white) & (s < 0.18)
    chromatic = (~black) & (~white) & (~gray)

    buckets: dict[str, np.ndarray] = {
        "red": chromatic & ((h_deg < 15) | (h_deg >= 345)),
        "orange": chromatic & (h_deg >= 15) & (h_deg < 40),
        "yellow": chromatic & (h_deg >= 40) & (h_deg < 70),
        "green": chromatic & (h_deg >= 70) & (h_deg < 160),
        "cyan": chromatic & (h_deg >= 160) & (h_deg < 195),
        "blue": chromatic & (h_deg >= 195) & (h_deg < 255),
        "purple": chromatic & (h_deg >= 255) & (h_deg < 305),
        "pink": chromatic & (h_deg >= 305) & (h_deg < 345),
        "white": white,
        "gray": gray,
        "black": black,
    }

    return {name: round(float(np.count_nonzero(mask)) / total, 4) for name, mask in buckets.items()}


def _compute_dominant_colors(image_rgb: np.ndarray, num_dominant: int = 5) -> list[dict[str, Any]]:
    """Extract dominant colors and their area ratios using deterministic K-means."""
    h, w, _ = image_rgb.shape
    # Downsample for fast, consistent clustering
    max_dim = 160
    scale = min(1.0, max_dim / float(max(h, w)))
    if scale < 1.0:
        resized = cv2.resize(
            image_rgb,
            (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        resized = image_rgb

    pixels = resized.reshape(-1, 3).astype(np.float32)
    unique_count = np.unique(pixels, axis=0).shape[0]
    k = max(1, min(num_dominant, unique_count))

    cv2.setRNGSeed(42)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(
        pixels, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS
    )

    counts = np.bincount(labels.flatten(), minlength=k)
    total = float(counts.sum())
    order = np.argsort(-counts)

    dominant: list[dict[str, Any]] = []
    for idx in order:
        r, g, b = [int(np.clip(round(c), 0, 255)) for c in centers[idx]]
        dominant.append(
            {
                "rgb": [r, g, b],
                "hex": f"#{r:02x}{g:02x}{b:02x}",
                "ratio": round(float(counts[idx]) / total, 4),
            }
        )
    return dominant


def analyze_colors(image_rgb: np.ndarray, num_dominant: int = 5) -> dict[str, Any]:
    """Analyze objective color properties of an RGB uint8 image.

    Args:
        image_rgb: RGB image array of shape (H, W, 3) and dtype uint8.
        num_dominant: Number of dominant palette colors to extract.

    Returns:
        Dictionary of numerical color features.
    """
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("image_rgb must have shape (H, W, 3)")

    rgb_float = image_rgb.astype(np.float32)
    rgb_mean = [round(float(x), 2) for x in rgb_float.mean(axis=(0, 1))]
    rgb_std = [round(float(x), 2) for x in rgb_float.std(axis=(0, 1))]

    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    h_deg = hsv[:, :, 0] * 2.0  # OpenCV H is [0, 179] -> [0, 358]
    s_norm = hsv[:, :, 1] / 255.0
    v_norm = hsv[:, :, 2] / 255.0

    # Circular statistics for hue on chromatic pixels
    chromatic_mask = (s_norm > 0.1) & (v_norm > 0.1)
    if np.any(chromatic_mask):
        h_rad = np.deg2rad(h_deg[chromatic_mask])
        sin_mean = float(np.mean(np.sin(h_rad)))
        cos_mean = float(np.mean(np.cos(h_rad)))
        hue_circ_mean = float(np.rad2deg(np.arctan2(sin_mean, cos_mean)) % 360.0)
        r_len = float(np.hypot(sin_mean, cos_mean))
        hue_circ_std = float(np.rad2deg(np.sqrt(max(0.0, -2.0 * np.log(max(r_len, 1e-6))))))

        hist, _ = np.histogram(h_deg[chromatic_mask], bins=12, range=(0.0, 360.0))
        hue_histogram = [round(float(c) / float(hist.sum()), 4) for c in hist]
    else:
        hue_circ_mean = 0.0
        hue_circ_std = 0.0
        hue_histogram = [0.0] * 12

    hsv_mean = [
        round(hue_circ_mean, 2),
        round(float(s_norm.mean()), 4),
        round(float(v_norm.mean()), 4),
    ]
    hsv_std = [
        round(hue_circ_std, 2),
        round(float(s_norm.std()), 4),
        round(float(v_norm.std()), 4),
    ]

    color_distribution = _classify_hsv_pixels(h_deg, s_norm, v_norm)
    dominant_colors = _compute_dominant_colors(image_rgb, num_dominant=num_dominant)

    # Color bias: 1 - normalized Shannon entropy of hue histogram (or dominant concentration)
    probs = np.array([p for p in hue_histogram if p > 0.0], dtype=np.float64)
    if probs.size > 1:
        entropy = -float(np.sum(probs * np.log2(probs)))
        max_entropy = float(np.log2(12.0))
        color_bias = round(max(0.0, min(1.0, 1.0 - entropy / max_entropy)), 4)
    elif probs.size == 1:
        color_bias = 1.0
    else:
        color_bias = 1.0

    # Warm vs cool vs neutral pixel ratios
    warm = color_distribution.get("red", 0.0) + color_distribution.get("orange", 0.0) + color_distribution.get("yellow", 0.0) + color_distribution.get("pink", 0.0)
    cool = color_distribution.get("green", 0.0) + color_distribution.get("cyan", 0.0) + color_distribution.get("blue", 0.0) + color_distribution.get("purple", 0.0)
    neutral = color_distribution.get("white", 0.0) + color_distribution.get("gray", 0.0) + color_distribution.get("black", 0.0)

    # Color contrast via Lab a* and b* dispersion
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2Lab).astype(np.float32)
    a_std = float(lab[:, :, 1].std())
    b_std = float(lab[:, :, 2].std())
    color_contrast = round(min(1.0, float(np.hypot(a_std, b_std)) / 90.0), 4)

    return {
        "rgb_mean": rgb_mean,
        "rgb_std": rgb_std,
        "hsv_mean": hsv_mean,
        "hsv_std": hsv_std,
        "hue_circular_mean_deg": round(hue_circ_mean, 2),
        "hue_histogram": hue_histogram,
        "color_distribution": color_distribution,
        "dominant_colors": dominant_colors,
        "color_bias": color_bias,
        "warm_cool_ratio": {
            "warm": round(warm, 4),
            "cool": round(cool, 4),
            "neutral": round(neutral, 4),
        },
        "color_contrast": color_contrast,
    }
