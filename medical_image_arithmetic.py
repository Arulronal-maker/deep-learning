"""
Exercise 4 - Image Arithmetic Operations
Application: Medical Image Enhancement and Comparison System

Reads two same-patient chest X-rays (before and after treatment), preprocesses
them, performs OpenCV addition, subtraction and weighted blending on both
grayscale and 3-channel (colour-format) images, displays labelled result
panels, and records mean pixel intensities and clipping statistics.

Run:
    python medical_image_arithmetic.py
    python medical_image_arithmetic.py --show
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

# Use a non-interactive backend unless interactive display is requested.
if "--show" not in sys.argv:
    import matplotlib

    matplotlib.use("Agg")

import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_IMAGE_1 = BASE_DIR / "input" / "before_treatment.png"
DEFAULT_IMAGE_2 = BASE_DIR / "input" / "after_treatment.png"
DEFAULT_OUTPUT_DIR = BASE_DIR / "outputs"

BLEND_WEIGHTS = [(0.5, 0.5), (0.7, 0.3), (0.3, 0.7)]


# ---------------------------------------------------------------------------
# Command-line options
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Medical image arithmetic: addition, subtraction and blending."
    )
    parser.add_argument("--image1", type=Path, default=DEFAULT_IMAGE_1,
                        help="First medical image (before treatment).")
    parser.add_argument("--image2", type=Path, default=DEFAULT_IMAGE_2,
                        help="Second medical image (after treatment).")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help="Directory for result images and statistics.")
    parser.add_argument("--show", action="store_true",
                        help="Open interactive display windows in addition to saving results.")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Steps 1 & 2: Select, load and preprocess the input medical images
# ---------------------------------------------------------------------------
def load_and_preprocess(path1: Path, path2: Path) -> dict:
    print("STEP 1 - SELECT AND LOAD INPUT MEDICAL IMAGES")
    for label, path in (("Image 1", path1), ("Image 2", path2)):
        if not path.is_file():
            raise FileNotFoundError(f"{label} was not found: {path}")

    # Inspect the stored format first (dimensions, bit depth, colour format).
    raw1 = cv2.imread(str(path1), cv2.IMREAD_UNCHANGED)
    raw2 = cv2.imread(str(path2), cv2.IMREAD_UNCHANGED)
    if raw1 is None or raw2 is None:
        raise RuntimeError("One or both images could not be decoded by OpenCV.")

    for label, raw, path in (("Image 1", raw1, path1), ("Image 2", raw2, path2)):
        fmt = "single-channel grayscale" if raw.ndim == 2 else f"{raw.shape[2]}-channel colour"
        print(
            f"  {label}: {path.name} loaded successfully | "
            f"height x width = {raw.shape[0]} x {raw.shape[1]} | "
            f"stored format = {fmt}, {raw.dtype}, min={raw.min()}, max={raw.max()}"
        )

    # Load as 3-channel uint8 BGR for the colour-format arithmetic path.
    color1 = cv2.imread(str(path1), cv2.IMREAD_COLOR)
    color2 = cv2.imread(str(path2), cv2.IMREAD_COLOR)
    if color1 is None or color2 is None:
        raise RuntimeError("One or both images could not be loaded with IMREAD_COLOR.")

    print("\nSTEP 2 - PREPROCESS THE IMAGES")
    print(f"  Image 1 before preprocessing: shape={color1.shape}, dtype={color1.dtype}")
    print(f"  Image 2 before preprocessing: shape={color2.shape}, dtype={color2.dtype}")

    # Resize both images to the same dimensions (the smaller common size).
    target_w = min(color1.shape[1], color2.shape[1])
    target_h = min(color1.shape[0], color2.shape[0])
    color1 = cv2.resize(color1, (target_w, target_h), interpolation=cv2.INTER_AREA)
    color2 = cv2.resize(color2, (target_w, target_h), interpolation=cv2.INTER_AREA)
    print(f"  Common target size: width={target_w}, height={target_h}")

    # Retain the 3-channel images for colour arithmetic and derive grayscale copies.
    gray1 = cv2.cvtColor(color1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(color2, cv2.COLOR_BGR2GRAY)
    print(f"  Resized 3-channel image 1: {color1.shape}; grayscale image 1: {gray1.shape}")
    print(f"  Resized 3-channel image 2: {color2.shape}; grayscale image 2: {gray2.shape}")

    channels_equal = bool(
        np.array_equal(color1[..., 0], color1[..., 1])
        and np.array_equal(color1[..., 1], color1[..., 2])
        and np.array_equal(color2[..., 0], color2[..., 1])
        and np.array_equal(color2[..., 1], color2[..., 2])
    )
    print(f"  Colour originals retained for colour operations. B=G=R in both: {channels_equal}")
    if channels_equal:
        print(
            "  Note: the source radiographs are monochrome, so the 3-channel copies have\n"
            "        identical B, G and R channels and the colour results match the\n"
            "        grayscale results numerically while remaining 3-channel images."
        )

    return {
        "color1": color1,
        "color2": color2,
        "gray1": gray1,
        "gray2": gray2,
        "channels_equal": channels_equal,
    }


# ---------------------------------------------------------------------------
# Steps 3, 4 & 5: Addition, subtraction and weighted blending
# ---------------------------------------------------------------------------
def perform_operations(data: dict) -> dict:
    g1, g2 = data["gray1"], data["gray2"]
    c1, c2 = data["color1"], data["color2"]

    # Step 3: saturating addition (values above 255 are clipped to 255).
    gray_add = cv2.add(g1, g2)
    color_add = cv2.add(c1, c2)

    # Step 4: saturating subtraction, Img1 - Img2 (negative values clip to 0).
    gray_sub = cv2.subtract(g1, g2)
    color_sub = cv2.subtract(c1, c2)

    # Step 5: weighted addition (blending) with equal and unequal weights.
    gray_blends = {}
    color_blends = {}
    for w1, w2 in BLEND_WEIGHTS:
        gray_blends[(w1, w2)] = cv2.addWeighted(g1, w1, g2, w2, 0.0)
        color_blends[(w1, w2)] = cv2.addWeighted(c1, w1, c2, w2, 0.0)

    # Collect per-domain result arrays for analysis and saving.
    gray_results = {
        "Original 1": g1,
        "Original 2": g2,
        "Addition": gray_add,
        "Subtraction": gray_sub,
        **{f"Blending {w1:.1f}/{w2:.1f}": img for (w1, w2), img in gray_blends.items()},
    }
    color_results = {
        "Original 1": c1,
        "Original 2": c2,
        "Addition": color_add,
        "Subtraction": color_sub,
        **{f"Blending {w1:.1f}/{w2:.1f}": img for (w1, w2), img in color_blends.items()},
    }

    return {
        "gray_add": gray_add,
        "gray_sub": gray_sub,
        "gray_blends": gray_blends,
        "color_add": color_add,
        "color_sub": color_sub,
        "color_blends": color_blends,
        "gray_results": gray_results,
        "color_results": color_results,
    }


# ---------------------------------------------------------------------------
# Step 7: Pixel intensity and clipping analysis
# ---------------------------------------------------------------------------
def _limit_masks(img: np.ndarray, img1: np.ndarray, img2: np.ndarray, kind: str) -> dict:
    """Return pixel counts for saturation, zero clipping and positive differences.

    A pixel is counted when at least one channel meets the condition. For these
    monochrome radiographs all channels are equal, so channel and pixel counts
    coincide.
    """
    arr = img.astype(np.int16)
    a1 = img1.astype(np.int16)
    a2 = img2.astype(np.int16)
    n_pixels = img.shape[0] * img.shape[1]

    if img.ndim == 3:
        at_255 = np.any(arr == 255, axis=2)
        zero_total = np.any(arr == 0, axis=2)
        neg_clipped = np.any((a1 < a2) & (arr == 0), axis=2)
        img1_gt_img2 = np.any(a1 > a2, axis=2)
    else:
        at_255 = arr == 255
        zero_total = arr == 0
        neg_clipped = (a1 < a2) & (arr == 0)
        img1_gt_img2 = a1 > a2

    result = {
        "total_pixels": n_pixels,
        "pixels_at_255": int(at_255.sum()),
        "pixels_at_255_pct": float(at_255.mean() * 100.0),
        "zero_pixels": int(zero_total.sum()),
        "zero_pixels_pct": float(zero_total.mean() * 100.0),
        "negative_clipped_pixels": int(neg_clipped.sum()) if kind == "subtraction" else "",
        "negative_clipped_pct": float(neg_clipped.mean() * 100.0) if kind == "subtraction" else "",
        "img1_gt_img2_pixels": int(img1_gt_img2.sum()),
        "img1_gt_img2_pct": float(img1_gt_img2.mean() * 100.0),
    }
    return result


def analyse_results(data: dict, ops: dict) -> list[dict]:
    g1, g2 = data["gray1"], data["gray2"]
    c1, c2 = data["color1"], data["color2"]
    mean_g1 = float(g1.mean())
    mean_g2 = float(g2.mean())
    mean_c1 = float(c1.mean())
    mean_c2 = float(c2.mean())

    rows: list[dict] = []

    def add_row(domain: str, name: str, img: np.ndarray, img1: np.ndarray,
                img2: np.ndarray, base_mean1: float, base_mean2: float,
                w1: str, w2: str, kind: str) -> None:
        mean = float(img.mean())
        row = {
            "domain": domain,
            "image_operation": name,
            "weight_image1": w1,
            "weight_image2": w2,
            "mean_intensity": mean,
            "change_vs_img1": mean - base_mean1,
            "change_vs_img2": mean - base_mean2,
        }
        row.update(_limit_masks(img, img1, img2, kind))
        rows.append(row)

    # Grayscale rows
    add_row("Grayscale", "Original 1 (Before)", g1, g1, g2, mean_g1, mean_g2, "", "", "original")
    add_row("Grayscale", "Original 2 (After)", g2, g1, g2, mean_g1, mean_g2, "", "", "original")
    add_row("Grayscale", "Addition (Img1 + Img2)", ops["gray_add"], g1, g2, mean_g1, mean_g2, "1.0", "1.0", "addition")
    add_row("Grayscale", "Subtraction (Img1 - Img2)", ops["gray_sub"], g1, g2, mean_g1, mean_g2, "1.0", "-1.0", "subtraction")
    for (w1, w2), img in ops["gray_blends"].items():
        add_row("Grayscale", f"Blending {w1:.1f}/{w2:.1f}", img, g1, g2, mean_g1, mean_g2,
                f"{w1:.1f}", f"{w2:.1f}", "blend")

    # Colour rows
    add_row("Colour (BGR)", "Original 1 (Before)", c1, c1, c2, mean_c1, mean_c2, "", "", "original")
    add_row("Colour (BGR)", "Original 2 (After)", c2, c1, c2, mean_c1, mean_c2, "", "", "original")
    add_row("Colour (BGR)", "Addition (Img1 + Img2)", ops["color_add"], c1, c2, mean_c1, mean_c2, "1.0", "1.0", "addition")
    add_row("Colour (BGR)", "Subtraction (Img1 - Img2)", ops["color_sub"], c1, c2, mean_c1, mean_c2, "1.0", "-1.0", "subtraction")
    for (w1, w2), img in ops["color_blends"].items():
        add_row("Colour (BGR)", f"Blending {w1:.1f}/{w2:.1f}", img, c1, c2, mean_c1, mean_c2,
                f"{w1:.1f}", f"{w2:.1f}", "blend")

    return rows


def write_statistics_csv(rows: list[dict], path: Path) -> None:
    fields = [
        "domain", "image_operation", "weight_image1", "weight_image2",
        "mean_intensity", "change_vs_img1", "change_vs_img2",
        "total_pixels", "pixels_at_255", "pixels_at_255_pct",
        "zero_pixels", "zero_pixels_pct",
        "negative_clipped_pixels", "negative_clipped_pct",
        "img1_gt_img2_pixels", "img1_gt_img2_pct",
    ]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            out = dict(row)
            for key in ("mean_intensity", "change_vs_img1", "change_vs_img2",
                        "pixels_at_255_pct", "zero_pixels_pct", "negative_clipped_pct",
                        "img1_gt_img2_pct"):
                out[key] = f"{out[key]:.4f}" if isinstance(out[key], (int, float)) else ""
            writer.writerow(out)


def print_analysis(rows: list[dict], channels_equal: bool) -> None:
    def get(domain: str, prefix: str) -> dict:
        for row in rows:
            if row["domain"] == domain and row["image_operation"].startswith(prefix):
                return row
        raise KeyError(prefix)

    g_add = get("Grayscale", "Addition")
    g_sub = get("Grayscale", "Subtraction")
    c_add = get("Colour (BGR)", "Addition")
    c_sub = get("Colour (BGR)", "Subtraction")

    print("\nSTEP 3 - IMAGE ADDITION")
    print(f"  Grayscale addition : mean={g_add['mean_intensity']:.2f}, "
          f"pixels at 255={g_add['pixels_at_255']} ({g_add['pixels_at_255_pct']:.2f}%)")
    print(f"  Colour addition    : mean={c_add['mean_intensity']:.2f}, "
          f"pixels with a channel at 255={c_add['pixels_at_255']} ({c_add['pixels_at_255_pct']:.2f}%)")

    print("\nSTEP 4 - IMAGE SUBTRACTION (Image 1 - Image 2)")
    print(f"  Grayscale subtraction: mean={g_sub['mean_intensity']:.2f}, "
          f"zero pixels={g_sub['zero_pixels']} ({g_sub['zero_pixels_pct']:.2f}%), "
          f"negative-clipped={g_sub['negative_clipped_pixels']} ({g_sub['negative_clipped_pct']:.2f}%), "
          f"Img1>Img2 pixels={g_sub['img1_gt_img2_pixels']} ({g_sub['img1_gt_img2_pct']:.2f}%)")
    print(f"  Colour subtraction   : mean={c_sub['mean_intensity']:.2f}, "
          f"zero pixels={c_sub['zero_pixels']} ({c_sub['zero_pixels_pct']:.2f}%), "
          f"negative-clipped={c_sub['negative_clipped_pixels']} ({c_sub['negative_clipped_pct']:.2f}%)")

    print("\nSTEP 5 - IMAGE BLENDING")
    for w1, w2 in BLEND_WEIGHTS:
        label = f"Blending {w1:.1f}/{w2:.1f}"
        g = get("Grayscale", label)
        c = get("Colour (BGR)", label)
        print(f"  {label}: grayscale mean={g['mean_intensity']:.2f} | colour mean={c['mean_intensity']:.2f}")

    print("\nSTEP 7 - MEAN PIXEL INTENSITY SUMMARY")
    header = f"  {'Domain':<12} {'Operation':<30} {'Weights':<10} {'Mean':>8} {'vs Img1':>9} {'vs Img2':>9}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for row in rows:
        if row["domain"] != "Grayscale":
            continue
        weights = (f"{row['weight_image1']}/{row['weight_image2']}"
                   if row["weight_image1"] != "" else "-")
        print(
            f"  {row['domain']:<12} {row['image_operation']:<30} {weights:<10} "
            f"{row['mean_intensity']:>8.2f} {row['change_vs_img1']:>+9.2f} {row['change_vs_img2']:>+9.2f}"
        )
    if channels_equal:
        print("  Colour values are in outputs/pixel_intensity_analysis.csv; for this pair they equal grayscale.")
    else:
        print("  Colour-domain values are recorded in outputs/pixel_intensity_analysis.csv.")


# ---------------------------------------------------------------------------
# Step 6: Display panels
# ---------------------------------------------------------------------------
def _imshow_bgr_or_gray(ax, img: np.ndarray, title: str) -> None:
    if img.ndim == 3:
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    else:
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    ax.set_title(title, fontsize=11.5, pad=7)
    ax.axis("off")


def make_step6_panel(data: dict, ops: dict, rows: list[dict], out_path: Path) -> None:
    """Single output window containing the eight images requested in Step 6."""
    means = {
        (r["domain"], r["image_operation"]): r["mean_intensity"] for r in rows
    }
    g_add_m = means[("Grayscale", "Addition (Img1 + Img2)")]
    g_sub_m = means[("Grayscale", "Subtraction (Img1 - Img2)")]
    g_bl_m = means[("Grayscale", "Blending 0.5/0.5")]
    c_add_m = means[("Colour (BGR)", "Addition (Img1 + Img2)")]
    c_sub_m = means[("Colour (BGR)", "Subtraction (Img1 - Img2)")]
    c_bl_m = means[("Colour (BGR)", "Blending 0.5/0.5")]

    panels = [
        (data["color1"], "Original Image 1\nBefore Treatment (3-channel input)"),
        (data["color2"], "Original Image 2\nAfter Treatment (3-channel input)"),
        (ops["gray_add"], f"Grayscale Addition\nmean = {g_add_m:.2f}"),
        (ops["gray_sub"], f"Grayscale Subtraction\nmean = {g_sub_m:.2f}"),
        (ops["gray_blends"][(0.5, 0.5)], f"Grayscale Blending (0.5 / 0.5)\nmean = {g_bl_m:.2f}"),
        (ops["color_add"], f"Colour Addition (BGR)\nmean = {c_add_m:.2f}"),
        (ops["color_sub"], f"Colour Subtraction (BGR)\nmean = {c_sub_m:.2f}"),
        (ops["color_blends"][(0.5, 0.5)], f"Colour Blending (0.5 / 0.5)\nmean = {c_bl_m:.2f}"),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(19.5, 11.2), facecolor="white")
    for ax, (img, title) in zip(axes.flat, panels):
        _imshow_bgr_or_gray(ax, img, title)

    fig.suptitle(
        "Exercise 4: Medical Image Arithmetic Operations - Result Display",
        fontsize=18, fontweight="bold", y=0.975,
    )
    fig.text(
        0.5, 0.94,
        "Same-patient chest X-rays: Image 1 = before treatment, Image 2 = after treatment  |  "
        "Resized to identical dimensions, uint8",
        ha="center", fontsize=10.5, color="#333333",
    )
    if data["channels_equal"]:
        footnote = (
            "Addition and subtraction use OpenCV saturation arithmetic (clip at 0 and 255). "
            "The radiographs are monochrome, so B = G = R in the 3-channel colour path."
        )
    else:
        footnote = (
            "Addition and subtraction use OpenCV saturation arithmetic (clip at 0 and 255). "
            "Colour operations are performed independently on the B, G and R channels."
        )
    fig.text(0.5, 0.018, footnote, ha="center", fontsize=9, color="#555555")
    fig.subplots_adjust(left=0.015, right=0.985, top=0.90, bottom=0.06, wspace=0.04, hspace=0.14)
    fig.savefig(out_path, dpi=150, facecolor="white")
    print(f"  Saved Step 6 display panel: {out_path.name}")
    if "--show" in sys.argv:
        return fig
    plt.close(fig)
    return None


def make_blend_comparison_panel(ops: dict, rows: list[dict], out_path: Path) -> None:
    """Compare weights 0.5/0.5, 0.7/0.3 and 0.3/0.7 for grayscale and colour."""
    means = {
        (r["domain"], r["image_operation"]): r["mean_intensity"] for r in rows
    }
    blend_order = [(0.7, 0.3), (0.5, 0.5), (0.3, 0.7)]
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 11.2), facecolor="white")

    for row_idx, (domain, key) in enumerate((("Grayscale", "gray_blends"), ("Colour (BGR)", "color_blends"))):
        for col_idx, (w1, w2) in enumerate(blend_order):
            img = ops[key][(w1, w2)]
            label = f"Blending {w1:.1f}/{w2:.1f}"
            mean = means[(domain, label)]
            prefix = "Grayscale" if domain == "Grayscale" else "Colour (BGR)"
            title = f"{prefix} Blending\nw1={w1:.1f}, w2={w2:.1f}  |  mean = {mean:.2f}"
            _imshow_bgr_or_gray(axes[row_idx, col_idx], img, title)

    fig.suptitle(
        "Step 5: Effect of Blend Weights (Img1 = before treatment, Img2 = after treatment)",
        fontsize=17, fontweight="bold", y=0.975,
    )
    fig.text(
        0.5, 0.94,
        "Larger weight on Image 1 gives a brighter, hazier result; larger weight on Image 2 gives a darker, clearer result.",
        ha="center", fontsize=10.5, color="#333333",
    )
    fig.text(
        0.5, 0.018,
        "Blend formula: output = w1 x Img1 + w2 x Img2, with w1 + w2 = 1. The 3-channel colour copies have B = G = R.",
        ha="center", fontsize=9, color="#555555",
    )
    fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.065, wspace=0.05, hspace=0.16)
    fig.savefig(out_path, dpi=150, facecolor="white")
    print(f"  Saved blend-weight comparison panel: {out_path.name}")
    if "--show" in sys.argv:
        return fig
    plt.close(fig)
    return None


def save_individual_results(ops: dict, output_dir: Path) -> None:
    gray_outputs = {
        "grayscale_addition.png": ops["gray_add"],
        "grayscale_subtraction.png": ops["gray_sub"],
        "grayscale_blending_50_50.png": ops["gray_blends"][(0.5, 0.5)],
        "grayscale_blending_70_30.png": ops["gray_blends"][(0.7, 0.3)],
        "grayscale_blending_30_70.png": ops["gray_blends"][(0.3, 0.7)],
    }
    color_outputs = {
        "colour_addition.png": ops["color_add"],
        "colour_subtraction.png": ops["color_sub"],
        "colour_blending_50_50.png": ops["color_blends"][(0.5, 0.5)],
        "colour_blending_70_30.png": ops["color_blends"][(0.7, 0.3)],
        "colour_blending_30_70.png": ops["color_blends"][(0.3, 0.7)],
    }
    for filename, img in {**gray_outputs, **color_outputs}.items():
        if not cv2.imwrite(str(output_dir / filename), img):
            raise RuntimeError(f"Failed to write {filename}")
    print(f"  Saved {len(gray_outputs) + len(color_outputs)} individual result images in {output_dir}")


# ---------------------------------------------------------------------------
# Main workflow
# ---------------------------------------------------------------------------
def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    data = load_and_preprocess(args.image1.resolve(), args.image2.resolve())
    ops = perform_operations(data)
    rows = analyse_results(data, ops)

    print("\nSTEP 6 - DISPLAY AND SAVE RESULTANT IMAGES")
    save_individual_results(ops, output_dir)
    panel1 = make_step6_panel(data, ops, rows, output_dir / "step6_result_panel.png")
    panel2 = make_blend_comparison_panel(ops, rows, output_dir / "blend_weight_comparison.png")

    print_analysis(rows, data["channels_equal"])
    write_statistics_csv(rows, output_dir / "pixel_intensity_analysis.csv")
    print(f"\nSaved step-by-step statistics CSV: {output_dir / 'pixel_intensity_analysis.csv'}")

    if args.show:
        plt.show()
    else:
        for fig in (panel1, panel2):
            if fig is not None:
                plt.close(fig)
        print("Run with --show to open the display windows interactively.")


if __name__ == "__main__":
    main()
