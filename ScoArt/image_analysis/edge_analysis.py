"""Edge and contour analysis module for ScoArt (Stage 1)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def _auto_canny(gray: np.ndarray, sigma: float = 0.33) -> np.ndarray:
    """Compute Canny edges with thresholds derived from median intensity."""
    median = float(np.median(gray))
    lower = int(max(10, (1.0 - sigma) * median))
    upper = int(min(255, max(lower + 20, (1.0 + sigma) * median)))
    return cv2.Canny(gray, lower, upper)


def analyze_edges(image_rgb: np.ndarray) -> dict[str, Any]:
    """Analyze edge density, strength, clarity, thickness, and spatial distribution.

    Args:
        image_rgb: RGB image array of shape (H, W, 3) and dtype uint8.

    Returns:
        Dictionary of numerical edge features.
    """
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("image_rgb must have shape (H, W, 3)")

    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)

    edges = _auto_canny(blurred)
    edge_mask = edges > 0
    edge_density = float(np.mean(edge_mask))

    # Sobel gradient magnitude
    grad_x = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.hypot(grad_x, grad_y)
    # Max theoretical Sobel magnitude for uint8 3x3 kernel is ~4*255*sqrt(2) ~= 1442
    grad_norm = np.clip(grad_mag / 1020.0, 0.0, 1.0)

    edge_strength_mean = float(grad_norm.mean())
    edge_strength_p90 = float(np.percentile(grad_norm, 90))

    # Clarity: Laplacian variance + gradient strength on detected edge pixels
    laplacian = cv2.Laplacian(gray, cv2.CV_32F)
    lap_var = float(laplacian.var())
    edge_clarity_score = float(min(1.0, np.log1p(lap_var) / 10.0))
    edge_contrast = float(grad_norm[edge_mask].mean()) if np.any(edge_mask) else 0.0

    # Estimated edge/stroke thickness using distance transform on strong gradient support
    strong_grad = (grad_mag > max(30.0, float(np.percentile(grad_mag, 85)))).astype(np.uint8)
    if np.any(strong_grad):
        dist = cv2.distanceTransform(strong_grad, cv2.DIST_L2, 3)
        nonzero_dist = dist[dist > 0]
        estimated_thickness = float(2.0 * nonzero_dist.mean()) if nonzero_dist.size > 0 else 0.0
    else:
        estimated_thickness = 0.0

    # 3x3 spatial distribution of edges
    h, w = edges.shape
    row_bounds = [0, h // 3, (2 * h) // 3, h]
    col_bounds = [0, w // 3, (2 * w) // 3, w]

    grid_counts = np.zeros((3, 3), dtype=np.float64)
    for r in range(3):
        for c in range(3):
            patch = edge_mask[row_bounds[r]:row_bounds[r + 1], col_bounds[c]:col_bounds[c + 1]]
            grid_counts[r, c] = float(np.count_nonzero(patch))

    total_edges = float(grid_counts.sum())
    if total_edges > 0:
        grid_dist = (grid_counts / total_edges).round(4).tolist()
    else:
        grid_dist = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]

    # Center vs periphery ratio
    y0, y1 = h // 4, (3 * h) // 4
    x0, x1 = w // 4, (3 * w) // 4
    center_density = float(np.mean(edge_mask[y0:y1, x0:x1])) if (y1 > y0 and x1 > x0) else 0.0
    edge_center_ratio = float(center_density / max(edge_density, 1e-6)) if edge_density > 0 else 0.0

    return {
        "edge_density": round(edge_density, 4),
        "edge_strength_mean": round(edge_strength_mean, 4),
        "edge_strength_p90": round(edge_strength_p90, 4),
        "edge_clarity_score": round(edge_clarity_score, 4),
        "edge_contrast": round(edge_contrast, 4),
        "laplacian_variance": round(lap_var, 2),
        "estimated_edge_thickness": round(estimated_thickness, 3),
        "edge_distribution_grid": grid_dist,
        "edge_center_ratio": round(min(4.0, edge_center_ratio), 4),
    }
