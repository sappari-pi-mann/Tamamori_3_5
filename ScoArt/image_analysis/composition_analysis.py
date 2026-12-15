"""Composition analysis module for ScoArt (Stage 1)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def _compute_visual_weight(image_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute a normalized visual weight map combining gradient energy and color deviation."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx, gy)

    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2Lab).astype(np.float32)
    lab_mean = lab.mean(axis=(0, 1), keepdims=True)
    color_dev = np.linalg.norm(lab - lab_mean, axis=2) / 100.0

    weight = 0.6 * grad_mag + 0.4 * color_dev
    max_w = float(weight.max())
    if max_w > 1e-6:
        weight_norm = weight / max_w
    else:
        weight_norm = np.zeros_like(weight)
    return weight_norm, grad_mag


def analyze_composition(image_rgb: np.ndarray) -> dict[str, Any]:
    """Analyze subject position, balance, center concentration, whitespace, and element distribution.

    Args:
        image_rgb: RGB image array of shape (H, W, 3) and dtype uint8.

    Returns:
        Dictionary of numerical composition features.
    """
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("image_rgb must have shape (H, W, 3)")

    h, w, _ = image_rgb.shape
    weight_map, grad_mag = _compute_visual_weight(image_rgb)
    total_weight = float(weight_map.sum())

    # Subject center of mass
    if total_weight > 1e-6:
        ys, xs = np.mgrid[0:h, 0:w]
        cx = float((xs * weight_map).sum() / total_weight) / max(1.0, float(w - 1))
        cy = float((ys * weight_map).sum() / total_weight) / max(1.0, float(h - 1))

        # Spatial spread (normalized std from centroid)
        dx = (xs / max(1.0, float(w - 1))) - cx
        dy = (ys / max(1.0, float(h - 1))) - cy
        spread = float(np.sqrt(((dx ** 2 + dy ** 2) * weight_map).sum() / total_weight))
    else:
        cx, cy = 0.5, 0.5
        spread = 0.0

    # Center concentration (central 50% box: [h/4:3h/4, w/4:3w/4])
    y0, y1 = h // 4, (3 * h) // 4
    x0, x1 = w // 4, (3 * w) // 4
    if total_weight > 1e-6 and y1 > y0 and x1 > x0:
        center_weight = float(weight_map[y0:y1, x0:x1].sum())
        center_concentration = center_weight / total_weight
    else:
        center_concentration = 0.25

    # Left-Right & Top-Bottom balance
    mid_x = w // 2
    mid_y = h // 2
    if total_weight > 1e-6:
        left_ratio = float(weight_map[:, :mid_x].sum() / total_weight)
        right_ratio = float(weight_map[:, mid_x:].sum() / total_weight)
        top_ratio = float(weight_map[:mid_y, :].sum() / total_weight)
        bottom_ratio = float(weight_map[mid_y:, :].sum() / total_weight)
    else:
        left_ratio = right_ratio = top_ratio = bottom_ratio = 0.5

    lr_balance_score = max(0.0, 1.0 - abs(left_ratio - right_ratio))
    tb_balance_score = max(0.0, 1.0 - abs(top_ratio - bottom_ratio))

    # Whitespace ratio: pixels with very low local gradient & low visual weight
    whitespace_mask = (grad_mag < 0.05) & (weight_map < 0.15)
    whitespace_ratio = float(np.mean(whitespace_mask))

    # Visual density: mean visual weight across the image
    visual_density = float(weight_map.mean())

    # 3x3 element distribution grid
    row_bounds = [0, h // 3, (2 * h) // 3, h]
    col_bounds = [0, w // 3, (2 * w) // 3, w]
    grid = np.zeros((3, 3), dtype=np.float64)
    for r in range(3):
        for c in range(3):
            grid[r, c] = float(
                weight_map[row_bounds[r]:row_bounds[r + 1], col_bounds[c]:col_bounds[c + 1]].sum()
            )
    if total_weight > 1e-6:
        grid_norm = (grid / total_weight).round(4).tolist()
    else:
        grid_norm = [[round(1.0 / 9.0, 4)] * 3 for _ in range(3)]

    return {
        "subject_position": {
            "x": round(cx, 4),
            "y": round(cy, 4),
        },
        "center_concentration": round(center_concentration, 4),
        "left_right_balance": {
            "left_ratio": round(left_ratio, 4),
            "right_ratio": round(right_ratio, 4),
            "balance_score": round(lr_balance_score, 4),
        },
        "top_bottom_balance": {
            "top_ratio": round(top_ratio, 4),
            "bottom_ratio": round(bottom_ratio, 4),
            "balance_score": round(tb_balance_score, 4),
        },
        "whitespace_ratio": round(whitespace_ratio, 4),
        "visual_density": round(visual_density, 4),
        "spatial_spread": round(min(1.0, spread), 4),
        "element_distribution_grid": grid_norm,
    }
