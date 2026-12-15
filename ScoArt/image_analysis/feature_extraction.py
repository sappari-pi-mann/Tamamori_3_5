"""Feature extraction, JSON export, and visualization for ScoArt (Stage 1)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

from image_analysis.brightness_analysis import analyze_brightness
from image_analysis.color_analysis import analyze_colors
from image_analysis.composition_analysis import analyze_composition
from image_analysis.edge_analysis import _auto_canny, analyze_edges
from image_analysis.shape_analysis import analyze_shapes


def load_image(image_path: str | Path, max_size: int = 800) -> np.ndarray:
    """Load an image file as an RGB uint8 NumPy array, resizing if larger than max_size."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")

    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode != "RGB":
            img = img.convert("RGB")
        w, h = img.size
        if max_size > 0 and max(w, h) > max_size:
            scale = max_size / float(max(w, h))
            new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
            img = img.resize(new_size, Image.Resampling.LANCZOS)
        return np.asarray(img, dtype=np.uint8)


def extract_features_from_array(image_rgb: np.ndarray) -> dict[str, Any]:
    """Run all Stage 1 image analysis modules on an RGB uint8 array."""
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("image_rgb must have shape (H, W, 3)")

    h, w, _ = image_rgb.shape
    return {
        "metadata": {
            "width": int(w),
            "height": int(h),
            "aspect_ratio": round(float(w) / max(1.0, float(h)), 4),
        },
        "color": analyze_colors(image_rgb),
        "brightness": analyze_brightness(image_rgb),
        "edge": analyze_edges(image_rgb),
        "shape": analyze_shapes(image_rgb),
        "composition": analyze_composition(image_rgb),
    }


def extract_features(image_path: str | Path, max_size: int = 800) -> dict[str, Any]:
    """Load an image from disk and extract all Stage 1 numerical features."""
    image_rgb = load_image(image_path, max_size=max_size)
    features = extract_features_from_array(image_rgb)
    features["metadata"]["source_path"] = str(Path(image_path))
    return features


def save_features_json(features: dict[str, Any], output_path: str | Path) -> Path:
    """Save extracted features dictionary to a JSON file."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(features, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def visualize_analysis(
    image_path: str | Path,
    features: dict[str, Any] | None = None,
    output_path: str | Path | None = None,
    show: bool = False,
    max_size: int = 800,
) -> Path | None:
    """Render a 6-panel summary visualization of the image analysis results."""
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    image_rgb = load_image(image_path, max_size=max_size)
    if features is None:
        features = extract_features_from_array(image_rgb)

    h, w, _ = image_rgb.shape
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    fig.suptitle(f"ScoArt Stage 1 Analysis: {Path(image_path).name}", fontsize=14, fontweight="bold")

    # 1. Original image + subject centroid
    ax_orig = axes[0, 0]
    ax_orig.imshow(image_rgb)
    cx = features["composition"]["subject_position"]["x"] * w
    cy = features["composition"]["subject_position"]["y"] * h
    ax_orig.scatter([cx], [cy], color="red", s=120, marker="+", linewidths=2, label="Subject Centroid")
    ax_orig.legend(loc="lower right", fontsize=8)
    ax_orig.set_title("Original Image & Subject Centroid")
    ax_orig.axis("off")

    # 2. Dominant colors bar
    ax_col = axes[0, 1]
    dom_colors = features["color"]["dominant_colors"]
    x_cursor = 0.0
    for item in dom_colors:
        ratio = item["ratio"]
        rgb_norm = [c / 255.0 for c in item["rgb"]]
        ax_col.add_patch(Rectangle((x_cursor, 0.2), ratio, 0.6, facecolor=rgb_norm, edgecolor="white"))
        if ratio >= 0.08:
            ax_col.text(
                x_cursor + ratio / 2.0,
                0.1,
                f"{item['hex']}\n{ratio * 100:.1f}%",
                ha="center",
                va="center",
                fontsize=8,
            )
        x_cursor += ratio
    ax_col.set_xlim(0, max(1.0, x_cursor))
    ax_col.set_ylim(0, 1)
    ax_col.set_title("Dominant Colors")
    ax_col.axis("off")

    # 3. Brightness & Saturation histograms
    ax_hist = axes[0, 2]
    b_hist = features["brightness"]["brightness_histogram"]
    s_hist = features["brightness"]["saturation_histogram"]
    bins = np.arange(len(b_hist))
    width = 0.38
    ax_hist.bar(bins - width / 2, b_hist, width=width, color="#4a4a4a", label="Brightness")
    ax_hist.bar(bins + width / 2, s_hist, width=width, color="#e67e22", label="Saturation")
    ax_hist.set_xticks(bins)
    ax_hist.set_xticklabels([f"{i}" for i in range(len(b_hist))])
    ax_hist.set_xlabel("Bin (0=Low, 7=High)")
    ax_hist.set_ylabel("Ratio")
    ax_hist.set_title("Brightness & Saturation Distribution")
    ax_hist.legend(fontsize=8)

    # 4. Edges & Straight Lines overlay
    ax_edge = axes[1, 0]
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    edges = _auto_canny(cv2.GaussianBlur(gray, (3, 3), 0))
    edge_vis = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
    min_dim = float(min(h, w))
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=max(20, int(min_dim * 0.06)),
        minLineLength=max(12, int(min_dim * 0.04)),
        maxLineGap=max(4, int(min_dim * 0.015)),
    )
    if lines is not None:
        for line in np.asarray(lines).reshape(-1, 4):
            cv2.line(edge_vis, (line[0], line[1]), (line[2], line[3]), (0, 220, 120), 2)
    ax_edge.imshow(edge_vis)
    ax_edge.set_title("Edges (White) & Straight Lines (Green)")
    ax_edge.axis("off")

    # 5. 3x3 Composition heatmap
    ax_comp = axes[1, 1]
    grid = np.array(features["composition"]["element_distribution_grid"], dtype=np.float32)
    im = ax_comp.imshow(grid, cmap="YlOrRd", vmin=0.0, vmax=max(0.25, float(grid.max())))
    for r in range(3):
        for c in range(3):
            ax_comp.text(c, r, f"{grid[r, c]:.2f}", ha="center", va="center", color="black", fontsize=10)
    fig.colorbar(im, ax=ax_comp, fraction=0.046, pad=0.04)
    ax_comp.set_xticks([0, 1, 2])
    ax_comp.set_yticks([0, 1, 2])
    ax_comp.set_title("Composition Weight (3x3 Grid)")

    # 6. Summary metrics text
    ax_txt = axes[1, 2]
    ax_txt.axis("off")
    col = features["color"]
    bri = features["brightness"]
    edg = features["edge"]
    shp = features["shape"]
    cmp = features["composition"]
    summary_lines = [
        f"Size: {w} x {h}",
        f"HSV Mean: H={col['hsv_mean'][0]}°, S={col['hsv_mean'][1]}, V={col['hsv_mean'][2]}",
        f"Warm/Cool/Neutral: {col['warm_cool_ratio']['warm']:.2f} / {col['warm_cool_ratio']['cool']:.2f} / {col['warm_cool_ratio']['neutral']:.2f}",
        f"Brightness Mean / Contrast: {bri['mean_brightness']:.2f} / {bri['rms_contrast']:.2f}",
        f"Saturation Mean: {bri['mean_saturation']:.2f}",
        f"Edge Density / Clarity: {edg['edge_density']:.3f} / {edg['edge_clarity_score']:.2f}",
        f"Straight / Curve Ratio: {shp['straight_line_ratio']:.2f} / {shp['curve_ratio']:.2f}",
        f"Line Regularity: {shp['line_regularity']:.2f}",
        f"Center Concentration: {cmp['center_concentration']:.2f}",
        f"L-R / T-B Balance: {cmp['left_right_balance']['balance_score']:.2f} / {cmp['top_bottom_balance']['balance_score']:.2f}",
        f"Whitespace Ratio: {cmp['whitespace_ratio']:.2f}",
    ]
    ax_txt.text(
        0.02,
        0.95,
        "\n".join(summary_lines),
        va="top",
        ha="left",
        fontsize=9.5,
        family="monospace",
        bbox={"boxstyle": "round", "facecolor": "#f5f5f5", "edgecolor": "#cccccc"},
    )
    ax_txt.set_title("Extracted Numerical Features")

    plt.tight_layout()
    saved_path: Path | None = None
    if output_path is not None:
        saved_path = Path(output_path)
        saved_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(saved_path, dpi=150)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return saved_path


def main() -> None:
    parser = argparse.ArgumentParser(description="ScoArt Stage 1 Image Analysis CLI")
    parser.add_argument("image_path", help="Path to input image file")
    parser.add_argument("--json-out", help="Optional path to save extracted features JSON")
    parser.add_argument("--vis-out", help="Optional path to save visualization PNG")
    parser.add_argument("--show", action="store_true", help="Display visualization window")
    args = parser.parse_args()

    features = extract_features(args.image_path)
    print(json.dumps(features, ensure_ascii=False, indent=2))

    if args.json_out:
        saved_json = save_features_json(features, args.json_out)
        print(f"Saved JSON: {saved_json}")

    if args.vis_out or args.show:
        saved_vis = visualize_analysis(
            args.image_path,
            features=features,
            output_path=args.vis_out,
            show=args.show,
        )
        if saved_vis:
            print(f"Saved Visualization: {saved_vis}")


if __name__ == "__main__":
    main()
