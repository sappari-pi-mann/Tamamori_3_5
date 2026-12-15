"""Line and shape analysis module for ScoArt (Stage 1)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from image_analysis.edge_analysis import _auto_canny


def _segments_intersect(
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    p4: tuple[float, float],
) -> bool:
    """Check if two 2D line segments (p1-p2 and p3-p4) intersect."""
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    x4, y4 = p4

    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-9:
        return False

    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
    u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / denom
    return 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0


def _compute_contour_curvatures(contours: list[np.ndarray]) -> list[float]:
    """Estimate turning-angle curvature along contours."""
    angles: list[float] = []
    for cnt in contours:
        if len(cnt) < 6:
            continue
        arc = cv2.arcLength(cnt, False)
        if arc < 12.0:
            continue
        approx = cv2.approxPolyDP(cnt, epsilon=max(1.5, 0.01 * arc), closed=False)
        pts = approx.reshape(-1, 2).astype(np.float64)
        if len(pts) < 3:
            continue
        for i in range(1, len(pts) - 1):
            v1 = pts[i] - pts[i - 1]
            v2 = pts[i + 1] - pts[i]
            n1 = np.linalg.norm(v1)
            n2 = np.linalg.norm(v2)
            if n1 < 1e-5 or n2 < 1e-5:
                continue
            cos_theta = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
            angle = float(np.arccos(cos_theta))  # 0 = straight, pi = 180 deg turn
            angles.append(angle)
    return angles


def analyze_shapes(image_rgb: np.ndarray) -> dict[str, Any]:
    """Analyze straight vs curved lines, direction, density, regularity, and intersections.

    Args:
        image_rgb: RGB image array of shape (H, W, 3) and dtype uint8.

    Returns:
        Dictionary of numerical shape and line features.
    """
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("image_rgb must have shape (H, W, 3)")

    h, w, _ = image_rgb.shape
    min_dim = float(min(h, w))
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = _auto_canny(blurred)

    # Contours for total line length and curvature
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    total_contour_len = float(sum(cv2.arcLength(c, False) for c in contours))

    # HoughLinesP for straight line segments
    min_line_len = max(12, int(min_dim * 0.04))
    max_line_gap = max(4, int(min_dim * 0.015))
    raw_lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=max(20, int(min_dim * 0.06)),
        minLineLength=min_line_len,
        maxLineGap=max_line_gap,
    )

    segments: list[tuple[tuple[float, float], tuple[float, float], float, float]] = []
    if raw_lines is not None:
        for line in np.asarray(raw_lines).reshape(-1, 4):
            x1, y1, x2, y2 = [float(v) for v in line]
            length = float(np.hypot(x2 - x1, y2 - y1))
            angle_deg = float(np.rad2deg(np.arctan2(y2 - y1, x2 - x1)) % 180.0)
            segments.append(((x1, y1), (x2, y2), length, angle_deg))

    total_straight_len = float(sum(seg[2] for seg in segments))

    if total_contour_len > 0:
        straight_line_ratio = float(min(1.0, total_straight_len / total_contour_len))
        curve_ratio = float(max(0.0, 1.0 - straight_line_ratio))
    else:
        straight_line_ratio = 0.0
        curve_ratio = 0.0

    # Curvature metrics
    turning_angles = _compute_contour_curvatures(contours)
    if turning_angles:
        mean_curvature = float(np.mean(turning_angles) / np.pi)
        std_curvature = float(np.std(turning_angles) / np.pi)
    else:
        mean_curvature = 0.0
        std_curvature = 0.0

    # Line direction & regularity
    if segments:
        angles = np.array([seg[3] for seg in segments], dtype=np.float64)
        lengths = np.array([seg[2] for seg in segments], dtype=np.float64)
        total_len = float(lengths.sum())

        # Horizontal: [0, 20) or [160, 180); Vertical: [70, 110]; Diagonal: otherwise
        horiz_mask = (angles < 20.0) | (angles >= 160.0)
        vert_mask = (angles >= 70.0) & (angles <= 110.0)
        diag_mask = (~horiz_mask) & (~vert_mask)

        horiz_ratio = float(lengths[horiz_mask].sum() / total_len)
        vert_ratio = float(lengths[vert_mask].sum() / total_len)
        diag_ratio = float(lengths[diag_mask].sum() / total_len)

        hist, bin_edges = np.histogram(angles, bins=18, range=(0.0, 180.0), weights=lengths)
        dom_idx = int(np.argmax(hist))
        dominant_angle = float((bin_edges[dom_idx] + bin_edges[dom_idx + 1]) / 2.0)

        probs = hist / max(float(hist.sum()), 1e-9)
        nonzero_p = probs[probs > 0]
        if nonzero_p.size > 1:
            entropy = -float(np.sum(nonzero_p * np.log2(nonzero_p)))
            line_regularity = float(max(0.0, min(1.0, 1.0 - entropy / np.log2(18.0))))
        else:
            line_regularity = 1.0
    else:
        horiz_ratio = 0.0
        vert_ratio = 0.0
        diag_ratio = 0.0
        dominant_angle = 0.0
        line_regularity = 0.0

    # Normalized line density (contour arc length per pixel, scaled)
    area = float(h * w)
    line_density = float(min(1.0, (total_contour_len / max(area, 1.0)) * 5.0))

    # Intersection ratio among top longest segments (capped at 120 for performance)
    top_segments = sorted(segments, key=lambda s: s[2], reverse=True)[:120]
    n_seg = len(top_segments)
    intersections = 0
    if n_seg >= 2:
        for i in range(n_seg):
            p1, p2, _, _ = top_segments[i]
            for j in range(i + 1, n_seg):
                p3, p4, _, _ = top_segments[j]
                if _segments_intersect(p1, p2, p3, p4):
                    intersections += 1
        max_possible = n_seg * (n_seg - 1) / 2.0
        intersection_ratio = float(min(1.0, (intersections / max(1.0, float(n_seg))) / 2.0))
        intersection_density = float(intersections / max_possible)
    else:
        intersection_ratio = 0.0
        intersection_density = 0.0

    return {
        "straight_line_ratio": round(straight_line_ratio, 4),
        "curve_ratio": round(curve_ratio, 4),
        "mean_curvature": round(mean_curvature, 4),
        "std_curvature": round(std_curvature, 4),
        "line_count": len(segments),
        "line_direction": {
            "horizontal": round(horiz_ratio, 4),
            "vertical": round(vert_ratio, 4),
            "diagonal": round(diag_ratio, 4),
            "dominant_angle_deg": round(dominant_angle, 2),
        },
        "line_density": round(line_density, 4),
        "line_regularity": round(line_regularity, 4),
        "line_intersection_ratio": round(intersection_ratio, 4),
        "line_intersection_count": intersections,
        "line_intersection_density": round(intersection_density, 4),
    }
