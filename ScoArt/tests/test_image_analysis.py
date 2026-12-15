"""Verification tests for ScoArt Stage 1 (image_analysis)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from image_analysis import (
    analyze_brightness,
    analyze_colors,
    analyze_composition,
    analyze_edges,
    analyze_shapes,
    extract_features,
    extract_features_from_array,
    save_features_json,
    visualize_analysis,
)


def _solid_image(rgb: tuple[int, int, int], size: tuple[int, int] = (120, 120)) -> np.ndarray:
    img = np.zeros((size[0], size[1], 3), dtype=np.uint8)
    img[:, :] = rgb
    return img


def test_different_colors_produce_different_results() -> None:
    red_img = _solid_image((220, 30, 30))
    blue_img = _solid_image((30, 60, 220))

    red_res = analyze_colors(red_img)
    blue_res = analyze_colors(blue_img)

    assert red_res["warm_cool_ratio"]["warm"] > 0.8
    assert blue_res["warm_cool_ratio"]["cool"] > 0.8
    assert red_res["rgb_mean"][0] > blue_res["rgb_mean"][0]
    assert blue_res["rgb_mean"][2] > red_res["rgb_mean"][2]
    assert red_res["dominant_colors"][0]["hex"] != blue_res["dominant_colors"][0]["hex"]


def test_brightness_and_saturation_accuracy() -> None:
    bright_img = _solid_image((230, 230, 230))
    dark_img = _solid_image((25, 25, 25))
    vivid_img = _solid_image((255, 0, 128))

    bright_res = analyze_brightness(bright_img)
    dark_res = analyze_brightness(dark_img)
    vivid_res = analyze_brightness(vivid_img)

    assert bright_res["mean_brightness"] > 0.85
    assert dark_res["mean_brightness"] < 0.15
    assert vivid_res["mean_saturation"] > 0.9
    assert bright_res["mean_saturation"] < 0.05


def test_edges_and_shapes_detection() -> None:
    # Straight grid image
    line_img = _solid_image((255, 255, 255), size=(200, 200))
    for pos in range(20, 200, 30):
        cv2.line(line_img, (pos, 10), (pos, 190), (0, 0, 0), 2)
        cv2.line(line_img, (10, pos), (190, pos), (0, 0, 0), 2)

    edge_res = analyze_edges(line_img)
    shape_res = analyze_shapes(line_img)

    assert edge_res["edge_density"] > 0.01
    assert edge_res["edge_clarity_score"] > 0.1
    assert shape_res["straight_line_ratio"] > 0.3
    assert shape_res["line_count"] > 0
    assert shape_res["line_intersection_count"] > 0

    # Curved circle image
    circle_img = _solid_image((255, 255, 255), size=(200, 200))
    cv2.circle(circle_img, (100, 100), 60, (0, 0, 0), 3)
    circle_shape = analyze_shapes(circle_img)
    assert circle_shape["curve_ratio"] > 0.5


def test_composition_balance_and_position() -> None:
    left_heavy = _solid_image((240, 240, 240), size=(200, 200))
    cv2.rectangle(left_heavy, (10, 40), (70, 160), (20, 20, 20), -1)

    comp_res = analyze_composition(left_heavy)
    assert comp_res["subject_position"]["x"] < 0.45
    assert comp_res["left_right_balance"]["left_ratio"] > comp_res["left_right_balance"]["right_ratio"]
    assert comp_res["whitespace_ratio"] > 0.5


def test_deterministic_repeatability() -> None:
    img = _solid_image((240, 240, 240), size=(160, 160))
    cv2.circle(img, (80, 80), 40, (200, 50, 50), -1)
    cv2.line(img, (10, 10), (150, 150), (30, 80, 200), 3)

    res1 = extract_features_from_array(img)
    res2 = extract_features_from_array(img)
    assert res1 == res2


def test_end_to_end_file_extraction_and_visualization(tmp_path: Path) -> None:
    sample_path = tmp_path / "sample.png"
    img = _solid_image((245, 240, 230), size=(240, 320))
    cv2.circle(img, (160, 120), 60, (210, 70, 50), -1)
    cv2.line(img, (20, 20), (300, 220), (30, 90, 180), 4)
    Image.fromarray(img).save(sample_path)

    features = extract_features(sample_path)
    assert "color" in features
    assert "brightness" in features
    assert "edge" in features
    assert "shape" in features
    assert "composition" in features

    json_path = save_features_json(features, tmp_path / "features.json")
    assert json_path.is_file()
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["metadata"]["width"] == 320

    vis_path = visualize_analysis(sample_path, features=features, output_path=tmp_path / "vis.png")
    assert vis_path is not None
    assert vis_path.is_file()
    assert vis_path.stat().st_size > 0
