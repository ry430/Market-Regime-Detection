"""
docs/generate_brand_assets.py

Builds the banner and icon described in docs/visual_asset_prompts.md
directly, as procedural vector art -- using the same matplotlib toolchain
that produces every chart in docs/images/, not an AI raster generator
(no text-to-image tool is available in this environment; see that file's
"Placement, once generated" note).

This is DECORATIVE illustration, not a data chart: the price-like path
below is a purely synthetic random walk generated for visual composition,
NOT the project's demo data and NOT a model output. It belongs in
docs/brand/, never docs/images/ -- keeping that split means "the images
changed" always means "the model output changed" for anyone diffing
docs/images/, per visual_asset_prompts.md.

Softly-blended color bands (rather than hard-edged rectangles) are built
from a Gaussian-kernel-weighted blend across the four regime colors --
deliberately the same mathematical shape as a soft cluster-membership
mixture, which is a fitting way to draw a regime-detection illustration
even though no actual model runs here.

Run with (from the project root):
    python docs/generate_brand_assets.py
"""

from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parent / "brand"

INK = "#1C1B1A"
PAPER = "#FAFAF8"
REGIME_SEQUENCE = ["#1B7A4D", "#B23A2E", "#C9750C", "#8A8680"]  # green, red, amber, gray -- calm rise, fall, volatile, quiet

plt.rcParams.update({"figure.facecolor": PAPER, "savefig.facecolor": PAPER})


def _hex_to_rgb(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[i : i + 2], 16) / 255 for i in (0, 2, 4)])


def _soft_band_image(
    width_px: int, height_px: int, n_segments: int, bandwidth: float = 0.09, max_strength: float = 0.32
) -> np.ndarray:
    """
    A (height_px, width_px, 3) image where each column's color is a
    Gaussian-kernel-weighted blend of REGIME_SEQUENCE[:n_segments], centered
    at n_segments evenly-spaced points along the width -- soft, overlapping
    "mixture" bands rather than hard rectangles. `max_strength` caps how far
    toward the pure regime color the wash ever goes (0.32 -> a pale tint,
    not the saturated hex value) so it reads as a wash ON paper, not a
    colored panel. Vertically, the wash fades further to pure paper toward
    the top and bottom edges (a cosine falloff) so paper visibly frames it.
    """
    colors = np.array([_hex_to_rgb(c) for c in REGIME_SEQUENCE[:n_segments]])
    centers = (np.arange(n_segments) + 0.5) / n_segments
    x = np.linspace(0, 1, width_px)

    weights = np.exp(-0.5 * ((x[:, None] - centers[None, :]) / bandwidth) ** 2)
    weights /= weights.sum(axis=1, keepdims=True)

    paper = _hex_to_rgb(PAPER)
    row_full = weights @ colors  # (width_px, 3) -- full-saturation horizontal blend
    row = paper[None, :] + max_strength * (row_full - paper[None, :])  # capped tint strength

    y = np.linspace(0, 1, height_px)
    fade_edge = 0.35
    vertical_strength = np.clip((0.5 - np.abs(y - 0.5)) / (0.5 - fade_edge), 0, 1)
    vertical_strength = 0.5 - 0.5 * np.cos(np.pi * vertical_strength)  # smooth (cosine) easing

    image = paper[None, None, :] + vertical_strength[:, None, None] * (row[None, :, :] - paper[None, None, :])
    return image


def _paper_grain(width_px: int, height_px: int, seed: int, strength: float = 0.035) -> np.ndarray:
    """Very subtle per-pixel luminance noise -- a light paper-fiber grain, not visible digital banding."""
    rng = np.random.RandomState(seed)
    noise = rng.normal(0, 1, size=(height_px, width_px))
    # Low-pass a little so it reads as fine grain, not sensor noise.
    from scipy.ndimage import gaussian_filter

    noise = gaussian_filter(noise, sigma=0.6)
    noise = noise / (np.abs(noise).max() + 1e-9)
    return noise * strength


def _organic_path(n_points: int, segment_specs, seed: int) -> np.ndarray:
    """
    A single random-walk path built from `segment_specs`
    (list of (drift, noise, n_points_in_segment)) concatenated end to end
    -- purely illustrative, tuned for visual pacing, not statistical
    realism (contrast docs/generate_synthetic_data.py, which IS tuned to
    be a reasonable stand-in for real return data).
    """
    rng = np.random.RandomState(seed)
    steps = []
    for drift, noise, n in segment_specs:
        steps.append(rng.normal(drift, noise, size=n))
    path = np.concatenate(steps)[:n_points]
    return np.cumsum(path)


def _draw(path: np.ndarray, band_image: np.ndarray, figsize, lw: float, margin_frac: float = 0.14):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_facecolor(PAPER)

    n = len(path)
    x_pad = n * 0.06  # breathing room so the line never touches the left/right edges
    y_span = path.max() - path.min()
    y_pad = y_span * margin_frac

    height_px, width_px = band_image.shape[0], band_image.shape[1]
    grain = _paper_grain(width_px, height_px, seed=3)
    composited = np.clip(band_image + grain[:, :, None], 0, 1)

    ax.imshow(
        composited, extent=(-x_pad, n - 1 + x_pad, path.min() - y_pad, path.max() + y_pad),
        aspect="auto", origin="lower", zorder=0, interpolation="bilinear",
    )
    ax.plot(np.arange(n), path, color=INK, lw=lw, solid_capstyle="round", zorder=2)

    ax.set_xlim(-x_pad, n - 1 + x_pad)
    ax.set_ylim(path.min() - y_pad, path.max() + y_pad)
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    return fig, ax


def _save(fig, stem: Path):
    """Save both PNG (optimized) and SVG. PNG is re-compressed via PIL after
    matplotlib writes it -- the grain texture is high-entropy noise that
    matplotlib's own PNG writer doesn't pack as tightly as it could."""
    from PIL import Image

    png_path = stem.with_suffix(".png")
    svg_path = stem.with_suffix(".svg")
    fig.savefig(png_path, dpi=150)
    fig.savefig(svg_path)
    Image.open(png_path).convert("RGB").save(png_path, optimize=True, compress_level=9)
    print(f"  wrote {png_path}")
    print(f"  wrote {svg_path}")


def make_banner():
    segment_specs = [
        (0.55, 0.9, 500),   # calm rise
        (-0.6, 1.3, 500),   # fall
        (0.0, 2.6, 500),    # volatile, jagged
        (0.02, 0.5, 500),   # quiet
    ]
    path = _organic_path(2000, segment_specs, seed=7)
    band_image = _soft_band_image(width_px=1600, height_px=800, n_segments=4)
    fig, _ax = _draw(path, band_image, figsize=(12.8, 6.4), lw=2.6)
    _save(fig, OUT_DIR / "banner")
    plt.close(fig)


def make_icon():
    # Two halves only (rise / fall), sharper and more compressed -- reads
    # clearly at small sizes, per the icon prompt in visual_asset_prompts.md.
    segment_specs = [
        (1.1, 0.5, 60),   # rise
        (-1.1, 0.5, 60),  # fall
    ]
    path = _organic_path(120, segment_specs, seed=11)
    band_image = _soft_band_image(width_px=800, height_px=800, n_segments=2, bandwidth=0.14)
    fig, _ax = _draw(path, band_image, figsize=(6.4, 6.4), lw=5.0, margin_frac=0.22)
    _save(fig, OUT_DIR / "icon")
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Generating banner...")
    make_banner()
    print("Generating icon...")
    make_icon()
    print(f"\nDone. Files in {OUT_DIR}")


if __name__ == "__main__":
    main()
