"""
Lab Exercise - 3: Geometric Image Transformations Using Python OpenCV
=====================================================================

Application: Image Editing and Photo Adjustment System

The application loads a photograph and performs the following geometric
transformations on BOTH a colour (BGR) version and its grayscale version:

    1. Scaling      : 50%, 150% and 200% of the original dimensions
    2. Translation  : horizontal (tx) and vertical (ty) shifts in pixels
    3. Rotation     : 45, 90 and 180 degrees counter-clockwise about the centre

Every transformed image is saved as a separate full-resolution file.  A
labelled comparison sheet (original + all seven transforms) is also saved and
displayed with OpenCV's HighGUI windows.

Usage
-----
    python geometric_transformations.py
    python geometric_transformations.py --image photo.jpg --tx 60 --ty -30
    python geometric_transformations.py --image photo.jpg --no-display

If no image is supplied, a synthetic sample photograph is generated at
``input/sample_photo.png`` so the program can be run immediately.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_IMAGE = BASE_DIR / "input" / "sample_photo.png"
DEFAULT_OUTPUT_DIR = BASE_DIR / "outputs"

SCALE_PERCENTAGES = (50, 150, 200)
ROTATION_ANGLES = (45, 90, 180)          # degrees, counter-clockwise (OpenCV)
DEFAULT_TX = 80                           # pixels, positive = right
DEFAULT_TY = 50                           # pixels, positive = down

# Colours used by the comparison sheet (OpenCV uses BGR order).
SHEET_BG = (24, 22, 20)
PANEL_BG = (38, 36, 34)
PANEL_VIEW_BG = (25, 27, 30)
PANEL_BORDER = (76, 72, 68)
TEXT_COLOUR = (244, 243, 239)
MUTED_COLOUR = (172, 168, 160)
MODE_ACCENTS = {
    "Colour": (64, 176, 255),             # warm amber
    "Grayscale": (228, 204, 166),         # cool silver
}


# --------------------------------------------------------------------------
# Data container
# --------------------------------------------------------------------------
@dataclass
class TransformResult:
    """One transformed image together with the text used to describe it."""

    title: str
    detail: str
    filename: str
    image: np.ndarray


@dataclass
class ModeOutput:
    """All results for one colour mode (Colour or Grayscale)."""

    mode: str
    results: list[TransformResult]
    sheet: np.ndarray
    sheet_path: Path


# --------------------------------------------------------------------------
# File helpers (Unicode-safe on Windows)
# --------------------------------------------------------------------------
def write_image(path: Path, image: np.ndarray) -> None:
    """Write a PNG/image to disk, including paths containing Unicode characters."""
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower() or ".png"
    ok, encoded = cv2.imencode(suffix, image)
    if not ok:
        raise OSError(f"OpenCV could not encode the image as '{suffix}': {path}")
    # Path.write_bytes handles Unicode paths correctly on Windows, unlike
    # passing a non-ASCII path directly to cv2.imwrite or ndarray.tofile.
    path.write_bytes(encoded.tobytes())


def read_colour_image(path: Path) -> np.ndarray:
    """Read any common image file as an 8-bit, 3-channel BGR image."""
    if not path.is_file():
        raise FileNotFoundError(f"Input image not found: {path}")
    data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    if data.size == 0:
        raise ValueError(f"Input image is empty: {path}")
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(
            f"Could not decode '{path}'. Use a valid image such as PNG, JPG or BMP."
        )
    return image


# --------------------------------------------------------------------------
# Core geometric transformations
# --------------------------------------------------------------------------
def scale_image(image: np.ndarray, percent: float) -> np.ndarray:
    """
    Resize an image to ``percent`` % of its original width and height.

    INTER_AREA is used for shrinking (50%) because it gives cleaner results;
    INTER_CUBIC is used for enlarging (150% and 200%) for sharper edges.
    Pixel dimensions are rounded to the nearest integer.
    """
    if percent <= 0:
        raise ValueError("Scale percentage must be positive.")

    height, width = image.shape[:2]
    factor = percent / 100.0
    new_width = max(1, int(width * factor + 0.5))
    new_height = max(1, int(height * factor + 0.5))
    interpolation = cv2.INTER_AREA if factor < 1.0 else cv2.INTER_CUBIC

    return cv2.resize(image, (new_width, new_height), interpolation=interpolation)


def translate_image(image: np.ndarray, tx: int, ty: int) -> np.ndarray:
    """
    Shift an image by ``tx`` pixels horizontally and ``ty`` pixels vertically.

    The 2x3 affine matrix is:
        [ 1  0  tx ]
        [ 0  1  ty ]
    Positive tx moves the image right, positive ty moves it down.  The output
    keeps the original canvas size; uncovered areas are filled with black.
    """
    height, width = image.shape[:2]
    matrix = np.float32([[1, 0, tx], [0, 1, ty]])
    return cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def rotate_image(image: np.ndarray, angle: float) -> np.ndarray:
    """
    Rotate an image counter-clockwise by ``angle`` degrees about its centre.

    OpenCV rotates around a pixel coordinate, so the true centre of the pixel
    grid is ((width - 1) / 2, (height - 1) / 2).  After building the rotation
    matrix with cv2.getRotationMatrix2D, the four corners are rotated to find
    the new bounding box.  The matrix is then shifted so the rotated image is
    centred on an expanded canvas.  This prevents clipping for 45 degrees and
    keeps 90/180 degree results pixel-exact (90 degrees swaps width/height).
    """
    height, width = image.shape[:2]
    centre_x = (width - 1) / 2.0
    centre_y = (height - 1) / 2.0

    matrix = cv2.getRotationMatrix2D((centre_x, centre_y), angle, 1.0)

    # Rotate the four corner pixel centres to measure the rotated bounds.
    corners = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float64,
    )
    # Round to 9 decimals to remove floating-point noise (for example
    # cos(90 deg) = 6.1e-17 must not turn a 640-pixel bound into 641).
    rotated = np.round(corners @ matrix[:, :2].T + matrix[:, 2], 9)

    min_x, min_y = rotated.min(axis=0)
    max_x, max_y = rotated.max(axis=0)

    # Integer bounds that fully contain every rotated corner.
    left = int(np.floor(min_x))
    top = int(np.floor(min_y))
    right = int(np.ceil(max_x))
    bottom = int(np.ceil(max_y))

    new_width = max(1, right - left + 1)
    new_height = max(1, bottom - top + 1)

    # Move the rotated image so its top-left bounds sit at (0, 0).
    matrix[0, 2] -= left
    matrix[1, 2] -= top

    return cv2.warpAffine(
        image,
        matrix,
        (new_width, new_height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def build_transformations(image: np.ndarray, tx: int, ty: int) -> list[TransformResult]:
    """Apply the seven required transformations and collect labelled results."""
    results: list[TransformResult] = []

    # 1. Scaling: 50%, 150% and 200%.
    for index, percent in enumerate(SCALE_PERCENTAGES, start=1):
        scaled = scale_image(image, percent)
        method = "INTER_AREA" if percent < 100 else "INTER_CUBIC"
        results.append(
            TransformResult(
                title=f"Scale {percent}%",
                detail=f"{scaled.shape[1]} x {scaled.shape[0]} px - {method}",
                filename=f"0{index}_scale_{percent}.png",
                image=scaled,
            )
        )

    # 2. Translation by the user-specified pixel distances.
    translated = translate_image(image, tx, ty)
    results.append(
        TransformResult(
            title="Translation",
            detail=f"tx = {tx:+d} px, ty = {ty:+d} px",
            filename=f"04_translate_tx{tx:+d}_ty{ty:+d}.png",
            image=translated,
        )
    )

    # 3. Rotation: 45, 90 and 180 degrees about the centre.
    base_width, base_height = image.shape[1], image.shape[0]
    for offset, angle in enumerate(ROTATION_ANGLES):
        rotated = rotate_image(image, angle)
        new_width, new_height = rotated.shape[1], rotated.shape[0]
        if (new_width, new_height) == (base_width, base_height):
            canvas_note = "same canvas size"
        elif (new_width, new_height) == (base_height, base_width):
            canvas_note = "swapped canvas"
        else:
            canvas_note = "expanded canvas"
        results.append(
            TransformResult(
                title=f"Rotate {angle} deg CCW",
                detail=f"{new_width} x {new_height} px - {canvas_note}",
                filename=f"0{5 + offset}_rotate_{angle}.png",
                image=rotated,
            )
        )

    return results


# --------------------------------------------------------------------------
# Comparison sheet (original + all transformed images in one picture)
# --------------------------------------------------------------------------
def _fit_thumbnail(
    image: np.ndarray, max_width: int, max_height: int
) -> np.ndarray:
    """Downscale an image to fit a box while preserving its aspect ratio."""
    height, width = image.shape[:2]
    factor = min(max_width / width, max_height / height, 1.0)
    new_width = max(1, int(round(width * factor)))
    new_height = max(1, int(round(height * factor)))
    if (new_width, new_height) == (width, height):
        return image.copy()
    interpolation = cv2.INTER_AREA if factor < 1.0 else cv2.INTER_CUBIC
    return cv2.resize(image, (new_width, new_height), interpolation=interpolation)


def _as_bgr(image: np.ndarray) -> np.ndarray:
    """Return a 3-channel copy so grayscale images can be placed on a colour sheet."""
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return image


def build_comparison_sheet(
    original: np.ndarray,
    results: Sequence[TransformResult],
    mode: str,
    tx: int,
    ty: int,
) -> np.ndarray:
    """
    Build a 4 x 2 contact sheet: Original, 3 scales, Translation and 3 rotations.

    Each image is fitted (never enlarged) into an equal panel so that every
    transformation is easy to compare.  Actual pixel dimensions are printed in
    every panel caption; full-resolution images are saved separately.
    """
    accent = MODE_ACCENTS.get(mode, (64, 176, 255))
    columns, rows = 4, 2
    pad, gap, row_gap = 18, 14, 14
    panel_w, panel_h = 360, 268
    caption_h = 50
    cell_h = panel_h + caption_h
    header_h = 84

    sheet_w = 2 * pad + columns * panel_w + (columns - 1) * gap
    panels_top = pad + header_h
    panels_bottom = panels_top + rows * cell_h + (rows - 1) * row_gap
    sheet_h = panels_bottom + 48

    sheet = np.full((sheet_h, sheet_w, 3), SHEET_BG, dtype=np.uint8)

    # ---- Header ----------------------------------------------------------
    cv2.rectangle(sheet, (pad, pad + 4), (pad + 5, pad + 48), accent, -1)
    heading = f"Geometric Image Transformations - {mode}"
    cv2.putText(
        sheet, heading, (pad + 18, pad + 32),
        cv2.FONT_HERSHEY_DUPLEX, 0.84, TEXT_COLOUR, 2, cv2.LINE_AA,
    )
    height, width = original.shape[:2]
    subtitle = (
        f"Original + 7 OpenCV transforms   |   tx = {tx:+d} px, ty = {ty:+d} px   "
        f"|   source {width} x {height} px"
    )
    cv2.putText(
        sheet, subtitle, (pad + 19, pad + 61),
        cv2.FONT_HERSHEY_SIMPLEX, 0.47, MUTED_COLOUR, 1, cv2.LINE_AA,
    )

    # Mode badge on the right-hand side of the header.
    badge_text = mode.upper()
    badge_scale, badge_thick = 0.50, 2
    (badge_w, badge_h), _ = cv2.getTextSize(
        badge_text, cv2.FONT_HERSHEY_DUPLEX, badge_scale, badge_thick
    )
    badge_w += 28
    badge_h += 20
    badge_x1 = sheet_w - pad - badge_w
    badge_y1 = pad + 8
    cv2.rectangle(
        sheet, (badge_x1, badge_y1), (badge_x1 + badge_w, badge_y1 + badge_h),
        accent, -1,
    )
    cv2.putText(
        sheet, badge_text,
        (badge_x1 + 14, badge_y1 + badge_h - 10),
        cv2.FONT_HERSHEY_DUPLEX, badge_scale, SHEET_BG, badge_thick, cv2.LINE_AA,
    )

    # ---- Panels ----------------------------------------------------------
    original_detail = f"{width} x {height} px - {mode.lower()} reference"
    panels: list[tuple[str, str, np.ndarray]] = [
        (f"Original ({mode})", original_detail, original)
    ]
    panels.extend((r.title, r.detail, r.image) for r in results)

    for index, (title, detail, image) in enumerate(panels[: columns * rows]):
        col = index % columns
        row = index // columns
        x = pad + col * (panel_w + gap)
        y = panels_top + row * (cell_h + row_gap)

        # Panel background and border.
        cv2.rectangle(sheet, (x, y), (x + panel_w - 1, y + cell_h - 1), PANEL_BG, -1)
        cv2.rectangle(
            sheet, (x, y), (x + panel_w - 1, y + panel_h - 1), PANEL_VIEW_BG, -1
        )

        # Thumbnail, centred inside the viewport.
        thumb = _as_bgr(_fit_thumbnail(image, panel_w - 16, panel_h - 14))
        th, tw = thumb.shape[:2]
        tx_pos = x + (panel_w - tw) // 2
        ty_pos = y + (panel_h - th) // 2
        sheet[ty_pos : ty_pos + th, tx_pos : tx_pos + tw] = thumb

        # Thin outline around the thumbnail so black borders remain visible.
        cv2.rectangle(
            sheet, (tx_pos - 1, ty_pos - 1), (tx_pos + tw, ty_pos + th),
            PANEL_BORDER, 1,
        )

        # Caption strip.
        caption_y = y + panel_h
        if index == 0:
            # Highlight the reference panel with a small accent marker.
            cv2.rectangle(
                sheet, (x + 12, caption_y + 9), (x + 15, caption_y + 22),
                accent, -1,
            )
            title_x = x + 23
        else:
            title_x = x + 13

        cv2.putText(
            sheet, title, (title_x, caption_y + 22),
            cv2.FONT_HERSHEY_DUPLEX, 0.58, TEXT_COLOUR, 1, cv2.LINE_AA,
        )
        cv2.putText(
            sheet, detail, (x + 13, caption_y + 41),
            cv2.FONT_HERSHEY_SIMPLEX, 0.43, MUTED_COLOUR, 1, cv2.LINE_AA,
        )
        cv2.rectangle(
            sheet, (x, y), (x + panel_w - 1, y + cell_h - 1), PANEL_BORDER, 1
        )

    # ---- Footer ----------------------------------------------------------
    footer_left = (
        "Positive rotation = counter-clockwise. Rotation keeps the full image on "
        "a fitted canvas; translation exposes black borders."
    )
    footer_right = "Thumbnails fitted to panels - full-resolution files saved separately."
    footer_y = sheet_h - 17
    cv2.putText(
        sheet, footer_left, (pad, footer_y),
        cv2.FONT_HERSHEY_SIMPLEX, 0.43, MUTED_COLOUR, 1, cv2.LINE_AA,
    )
    (fr_w, _), _ = cv2.getTextSize(
        footer_right, cv2.FONT_HERSHEY_SIMPLEX, 0.43, 1
    )
    cv2.putText(
        sheet, footer_right, (sheet_w - pad - fr_w, footer_y),
        cv2.FONT_HERSHEY_SIMPLEX, 0.43, MUTED_COLOUR, 1, cv2.LINE_AA,
    )

    return sheet


# --------------------------------------------------------------------------
# Display with OpenCV HighGUI
# --------------------------------------------------------------------------
def get_screen_size() -> tuple[int, int]:
    """Return the desktop resolution, falling back to 1366 x 768 if unknown."""
    try:
        import tkinter as tk

        root = tk.Tk()
        root.withdraw()
        size = (root.winfo_screenwidth(), root.winfo_screenheight())
        root.destroy()
        return size
    except Exception:
        return 1366, 768


def _resize_for_display(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize an image to exact display dimensions using a quality-aware filter."""
    source_h, source_w = image.shape[:2]
    if (source_w, source_h) == (width, height):
        return image
    interpolation = cv2.INTER_AREA if width < source_w else cv2.INTER_CUBIC
    return cv2.resize(image, (width, height), interpolation=interpolation)


def display_results(outputs: Sequence[ModeOutput]) -> None:
    """
    Display the comparison sheet for each mode in an OpenCV HighGUI window.

    Each sheet shows the original image next to all seven transformed images:
        Original | Scale 50% | Scale 150% | Scale 200%
        Translation | Rotate 45 | Rotate 90 | Rotate 180
    The resizable window is fitted to the desktop so the whole sheet is visible.
    Press any key to advance from Colour to Grayscale, then any key to finish.
    """
    screen_w, screen_h = get_screen_size()
    margin_x, top, bottom = 24, 50, 78
    available_w = max(320, screen_w - 2 * margin_x)
    available_h = max(240, screen_h - top - bottom)

    for index, output in enumerate(outputs):
        sheet = output.sheet
        sheet_h, sheet_w = sheet.shape[:2]

        # Fit the whole sheet inside the desktop work area, never enlarge it.
        scale = min(1.0, available_w / sheet_w, available_h / sheet_h)
        view_w = max(1, int(round(sheet_w * scale)))
        view_h = max(1, int(round(sheet_h * scale)))
        sheet_view = _resize_for_display(sheet, view_w, view_h)

        window = f"Original + All Transformations - {output.mode}"
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, view_w, view_h)
        x_pos = max(0, (screen_w - view_w) // 2)
        y_pos = top + max(0, (available_h - view_h) // 2)
        cv2.moveWindow(window, x_pos, y_pos)
        cv2.imshow(window, sheet_view)

        if index < len(outputs) - 1:
            print(
                f"\nShowing '{window}': original + 7 transformed images.\n"
                f"Press any key in the OpenCV window to continue to "
                f"{outputs[index + 1].mode}..."
            )
        else:
            print(
                f"\nShowing '{window}': original + 7 transformed images.\n"
                "Press any key in the OpenCV window to close the preview."
            )
        sys.stdout.flush()
        cv2.waitKey(0)
        cv2.destroyWindow(window)
        cv2.waitKey(1)

    cv2.destroyAllWindows()


# --------------------------------------------------------------------------
# Synthetic sample photograph (used when no input image is supplied)
# --------------------------------------------------------------------------
def create_sample_photo() -> np.ndarray:
    """
    Create a 640 x 480 synthetic 'studio sample' photograph.

    The asymmetric scene (balloon on the left, sun on the right, text badge
    at the top, colour swatches and grey wedge at the bottom) makes scaling,
    translation and the direction of rotation easy to verify visually.
    """
    width, height = 640, 480
    horizon = 300
    image = np.zeros((height, width, 3), dtype=np.uint8)

    # Sky: deep blue at the top fading to a warm glow near the horizon.
    sky_top = np.array([196, 108, 40], dtype=np.float64)      # BGR
    sky_bottom = np.array([122, 190, 244], dtype=np.float64)  # BGR
    sky = sky_top + (sky_bottom - sky_top) * np.linspace(0.0, 1.0, horizon)[:, None]
    image[:horizon] = sky[:, None, :].astype(np.uint8)

    # Soft sun glow (additive, blurred) and a crisp sun disc.
    glow = np.zeros_like(image)
    cv2.circle(glow, (492, 92), 82, (30, 115, 215), -1, cv2.LINE_AA)
    cv2.circle(glow, (492, 92), 56, (55, 170, 245), -1, cv2.LINE_AA)
    glow = cv2.GaussianBlur(glow, (0, 0), 18)
    glow = np.clip(glow.astype(np.float32) * 0.62, 0, 255).astype(np.uint8)
    image = cv2.add(image, glow)
    cv2.circle(image, (492, 92), 34, (72, 212, 255), -1, cv2.LINE_AA)
    cv2.circle(image, (492, 92), 26, (122, 236, 255), -1, cv2.LINE_AA)

    # Thin clouds (soft white glows).
    clouds = np.zeros_like(image)
    for centre, axes in [
        ((300, 82), (72, 13)), ((350, 72), (55, 15)), ((255, 94), (46, 10)),
        ((84, 135), (44, 9)), ((120, 140), (32, 8)), ((575, 148), (36, 8)),
    ]:
        cv2.ellipse(clouds, centre, axes, 0, 0, 360, (238, 230, 222), -1, cv2.LINE_AA)
    clouds = cv2.GaussianBlur(clouds, (0, 0), 5.0)
    clouds = np.clip(clouds.astype(np.float32) * 0.42, 0, 255).astype(np.uint8)
    image = cv2.add(image, clouds)

    # Hot-air balloon on the left: envelope with stripes, ropes and basket.
    balloon_cx, balloon_cy = 152, 116
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.ellipse(mask, (balloon_cx, balloon_cy), (39, 47), 0, 0, 360, 255, -1, cv2.LINE_AA)
    envelope = image.copy()
    cv2.ellipse(envelope, (balloon_cx, balloon_cy), (39, 47), 0, 0, 360,
                (52, 62, 232), -1, cv2.LINE_AA)                       # red
    cv2.ellipse(envelope, (balloon_cx - 15, balloon_cy), (16, 46), 0, 0, 360,
                (222, 188, 52), -1, cv2.LINE_AA)                      # teal-blue
    cv2.ellipse(envelope, (balloon_cx + 15, balloon_cy), (13, 45), 0, 0, 360,
                (36, 150, 248), -1, cv2.LINE_AA)                      # orange
    cv2.ellipse(envelope, (balloon_cx, balloon_cy), (7, 45), 0, 0, 360,
                (64, 72, 240), -1, cv2.LINE_AA)                       # red centre
    alpha = (mask.astype(np.float32) / 255.0)[..., None]
    image = (image.astype(np.float32) * (1.0 - alpha) +
             envelope.astype(np.float32) * alpha).astype(np.uint8)
    # Ropes and basket.
    cv2.line(image, (balloon_cx - 17, balloon_cy + 43),
             (balloon_cx - 8, balloon_cy + 71), (66, 56, 48), 1, cv2.LINE_AA)
    cv2.line(image, (balloon_cx + 17, balloon_cy + 43),
             (balloon_cx + 8, balloon_cy + 71), (66, 56, 48), 1, cv2.LINE_AA)
    cv2.rectangle(image, (balloon_cx - 9, balloon_cy + 70),
                  (balloon_cx + 9, balloon_cy + 86), (38, 72, 122), -1)
    cv2.rectangle(image, (balloon_cx - 9, balloon_cy + 70),
                  (balloon_cx + 9, balloon_cy + 86), (96, 150, 205), 1)

    # Distant purple mountain range with a few pale snow caps.
    far_range = np.array([
        [0, horizon], [0, 262], [55, 238], [110, 208], [160, 244],
        [220, 228], [285, 258], [340, 236], [400, 268], [455, 240],
        [512, 262], [565, 232], [615, 252], [640, 242], [640, horizon],
    ], dtype=np.int32)
    cv2.fillPoly(image, [far_range], (128, 92, 106), cv2.LINE_AA)
    for cap in [
        [(110, 208), (95, 221), (103, 217), (110, 224), (116, 217), (124, 221)],
        [(455, 240), (444, 250), (450, 248), (455, 253), (461, 247), (467, 250)],
        [(565, 232), (552, 244), (559, 241), (565, 247), (571, 240), (578, 244)],
    ]:
        cv2.fillPoly(image, [np.array(cap, dtype=np.int32)], (224, 214, 220), cv2.LINE_AA)

    # Darker foothills along the horizon.
    foothills = np.array([
        [0, horizon], [0, 277], [48, 266], [102, 282], [168, 266],
        [236, 282], [300, 270], [370, 285], [430, 268], [498, 281],
        [558, 267], [640, 277], [640, horizon],
    ], dtype=np.int32)
    cv2.fillPoly(image, [foothills], (86, 92, 54), cv2.LINE_AA)

    # Lake below the horizon: bright near the horizon, deeper toward the front.
    lake_h = 92
    lake_top = np.array([236, 203, 152], dtype=np.float64)
    lake_bottom = np.array([154, 118, 50], dtype=np.float64)
    lake = lake_top + (lake_bottom - lake_top) * np.linspace(0.0, 1.0, lake_h)[:, None]
    image[horizon : horizon + lake_h] = lake[:, None, :].astype(np.uint8)

    # Sun reflection and gentle ripples on the water.
    water = image.copy()
    for yy, half_w, thickness, colour in [
        (307, 25, 5, (126, 226, 255)), (319, 37, 5, (92, 204, 250)),
        (332, 27, 4, (82, 190, 246)), (346, 43, 4, (72, 177, 238)),
        (360, 24, 3, (60, 160, 222)),
    ]:
        cv2.ellipse(water, (492, yy), (half_w, thickness // 2 + 1),
                    0, 0, 360, colour, -1, cv2.LINE_AA)
    for x1, x2, yy, colour in [
        (30, 150, 314, (228, 222, 208)), (170, 290, 326, (228, 222, 208)),
        (355, 430, 338, (230, 224, 210)), (560, 620, 318, (228, 222, 208)),
        (50, 190, 350, (224, 216, 202)), (225, 330, 362, (220, 212, 198)),
        (420, 580, 352, (226, 218, 204)), (380, 460, 376, (210, 204, 190)),
        (70, 140, 374, (208, 202, 188)),
    ]:
        cv2.line(water, (x1, yy), (x2, yy), colour, 1, cv2.LINE_AA)
    image = cv2.addWeighted(water, 0.72, image, 0.28, 0)

    # Foreground meadow bank (soft curved top edge, shaded toward the bottom).
    bank = np.array([
        [0, 376], [70, 366], [155, 371], [245, 381], [340, 386],
        [425, 377], [520, 366], [600, 359], [640, 362], [640, 480], [0, 480],
    ], dtype=np.int32)
    bank_mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(bank_mask, [bank], 255, cv2.LINE_AA)
    grass_top = np.array([72, 150, 84], dtype=np.float64)
    grass_bottom = np.array([22, 70, 36], dtype=np.float64)
    grass = grass_top + (grass_bottom - grass_top) * np.linspace(0.0, 1.0, height)[:, None]
    grass_img = np.repeat(grass[:, None, :], width, axis=1).astype(np.uint8)
    alpha = (bank_mask.astype(np.float32) / 255.0)[..., None]
    image = (image.astype(np.float32) * (1.0 - alpha) +
             grass_img.astype(np.float32) * alpha).astype(np.uint8)

    # Faint 80-pixel grid to make geometry easy to check visually.
    grid = image.copy()
    for x in range(80, width, 80):
        cv2.line(grid, (x, 0), (x, height - 1), (255, 255, 255), 1)
    for y in range(80, height, 80):
        cv2.line(grid, (0, y), (width - 1, y), (255, 255, 255), 1)
    image = cv2.addWeighted(grid, 0.12, image, 0.88, 0)

    # ---- Studio overlays (kept crisp, drawn after the grid) --------------
    # Translucent dark title card, top-left.
    card = image.copy()
    cv2.rectangle(card, (20, 18), (296, 88), (20, 23, 30), -1)
    image = cv2.addWeighted(card, 0.80, image, 0.20, 0)
    cv2.rectangle(image, (20, 18), (26, 88), (64, 176, 255), -1)
    cv2.putText(image, "PHOTO STUDIO", (40, 47), cv2.FONT_HERSHEY_DUPLEX,
                0.70, (246, 244, 240), 2, cv2.LINE_AA)
    cv2.putText(image, "Geometric Transformations Lab", (40, 72),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (196, 202, 212), 1, cv2.LINE_AA)

    # "TOP" badge, top-centre: makes rotation direction obvious.
    badge = (306, 20, 386, 52)
    cv2.rectangle(image, (badge[0], badge[1]), (badge[2], badge[3]),
                  (64, 176, 255), -1, cv2.LINE_AA)
    (top_w, top_h), _ = cv2.getTextSize("TOP", cv2.FONT_HERSHEY_DUPLEX, 0.55, 2)
    top_x = (badge[0] + badge[2] - top_w) // 2
    top_y = (badge[1] + badge[3] + top_h) // 2
    cv2.putText(image, "TOP", (top_x, top_y), cv2.FONT_HERSHEY_DUPLEX,
                0.55, (24, 22, 20), 2, cv2.LINE_AA)

    # Colour swatch strip, bottom-left.
    swatch_panel = image.copy()
    cv2.rectangle(swatch_panel, (20, 422), (260, 468), (22, 25, 30), -1)
    image = cv2.addWeighted(swatch_panel, 0.80, image, 0.20, 0)
    swatches = [
        (40, 45, 230), (30, 140, 250), (30, 215, 250),
        (60, 180, 70), (220, 200, 40), (180, 60, 220),
    ]
    for i, colour in enumerate(swatches):
        x1 = 28 + i * 38
        cv2.rectangle(image, (x1, 430), (x1 + 34, 460), colour, -1)
        cv2.rectangle(image, (x1, 430), (x1 + 34, 460), (244, 244, 240), 1)

    # Grey step wedge, bottom-right.
    wedge_panel = image.copy()
    cv2.rectangle(wedge_panel, (445, 422), (620, 468), (22, 25, 30), -1)
    image = cv2.addWeighted(wedge_panel, 0.80, image, 0.20, 0)
    for i, level in enumerate((30, 75, 120, 165, 210, 245)):
        x1 = 453 + i * 27
        cv2.rectangle(image, (x1, 430), (x1 + 24, 460),
                      (level, level, level), -1)
        cv2.rectangle(image, (x1, 430), (x1 + 24, 460), (244, 244, 240), 1)

    # Thin pale frame around the full canvas so image bounds are visible.
    cv2.rectangle(image, (1, 1), (width - 2, height - 2), (242, 242, 238), 2)
    return image


# --------------------------------------------------------------------------
# Application pipeline
# --------------------------------------------------------------------------
def process_image(
    image_path: Path,
    output_dir: Path,
    tx: int,
    ty: int,
) -> list[ModeOutput]:
    """Run all transformations for colour and grayscale and save every output."""
    colour = read_colour_image(image_path)
    grayscale = cv2.cvtColor(colour, cv2.COLOR_BGR2GRAY)

    height, width = colour.shape[:2]
    tx_direction = "no shift" if tx == 0 else ("right" if tx > 0 else "left")
    ty_direction = "no shift" if ty == 0 else ("down" if ty > 0 else "up")
    print(f"Input image      : {image_path.resolve()}")
    print(f"Source size      : {width} x {height} px")
    print(f"Translation      : tx = {tx:+d} px ({tx_direction}), "
          f"ty = {ty:+d} px ({ty_direction})")
    print(f"Output directory : {output_dir.resolve()}")

    outputs: list[ModeOutput] = []
    for mode, base_image in (("Colour", colour), ("Grayscale", grayscale)):
        mode_dir = output_dir / mode.lower()
        mode_dir.mkdir(parents=True, exist_ok=True)

        results = build_transformations(base_image, tx, ty)
        print(f"\n[{mode}]")
        for result in results:
            destination = mode_dir / result.filename
            write_image(destination, result.image)
            rh, rw = result.image.shape[:2]
            print(f"  Saved {result.filename:<34} {rw:>4} x {rh:<4} px")

        sheet = build_comparison_sheet(base_image, results, mode, tx, ty)
        sheet_path = output_dir / f"comparison_{mode.lower()}.png"
        write_image(sheet_path, sheet)
        print(f"  Saved {sheet_path.name:<34} {sheet.shape[1]:>4} x {sheet.shape[0]:<4} px")

        outputs.append(
            ModeOutput(
                mode=mode,
                results=results,
                sheet=sheet,
                sheet_path=sheet_path,
            )
        )

    return outputs


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Apply scaling (50/150/200%), translation (tx, ty) and rotation "
            "(45/90/180 deg) to both colour and grayscale images using OpenCV."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--image", type=Path, default=None,
        help="input photograph (PNG, JPG, BMP, TIFF, ...). "
             "If omitted, the sample image is used.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
        help="folder in which transformed images and comparison sheets are saved",
    )
    parser.add_argument(
        "--tx", type=int, default=DEFAULT_TX,
        help="horizontal shift in pixels; positive moves right, negative moves left",
    )
    parser.add_argument(
        "--ty", type=int, default=DEFAULT_TY,
        help="vertical shift in pixels; positive moves down, negative moves up",
    )
    parser.add_argument(
        "--no-display", action="store_true",
        help="save all files without opening OpenCV preview windows",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)

    image_path: Path = args.image if args.image is not None else DEFAULT_IMAGE
    if args.image is None and not image_path.is_file():
        print(f"[info] Sample image not found; generating {image_path} ...")
        write_image(image_path, create_sample_photo())

    output_dir: Path = args.output_dir
    try:
        outputs = process_image(image_path, output_dir, args.tx, args.ty)
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"\nError: {exc}", file=sys.stderr)
        return 1

    if not args.no_display:
        try:
            display_results(outputs)
        except cv2.error as exc:
            print(
                "\n[warning] OpenCV could not open a HighGUI window on this "
                f"system ({exc}). All output files were saved successfully; "
                "use --no-display on headless systems.",
                file=sys.stderr,
            )
            return 1
    else:
        print("\nPreview windows skipped (--no-display).")

    print("\nDone. All transformed images and comparison sheets were saved.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
