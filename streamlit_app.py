"""
Lab Exercise 3 - Geometric Image Transformations (Streamlit web version)

The same OpenCV transformations as geometric_transformations.py:
    * Scaling      : 50%, 150% and 200%
    * Translation  : user-defined horizontal (tx) and vertical (ty) shift
    * Rotation     : 45, 90 and 180 degrees counter-clockwise about the centre

Every transformation is applied to both the colour image and its grayscale
version. The original and all seven results are shown on the page, and each
result can be downloaded or saved to the outputs/ folder as a separate PNG.

Run from a terminal:
    python -m streamlit run streamlit_app.py

Run from Visual Studio:
    Open run_streamlit.py and press F5.
"""

from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from geometric_transformations import (
    BASE_DIR,
    DEFAULT_IMAGE,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_TX,
    DEFAULT_TY,
    TransformResult,
    build_comparison_sheet,
    build_transformations,
    create_sample_photo,
    write_image,
)

ALLOWED_TYPES = ["png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"]
SAMPLE_NAME = "sample_photo"


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------
def decode_image(image_bytes: bytes) -> np.ndarray:
    """Convert uploaded file bytes into an 8-bit colour (BGR) OpenCV image."""
    if not image_bytes:
        raise ValueError("The uploaded file is empty.")
    data = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(
            "Could not read the uploaded file as an image. Please upload a "
            "valid PNG, JPG, JPEG, BMP, TIFF or WebP image."
        )
    return image


def encode_png(image: np.ndarray) -> bytes:
    """Encode an OpenCV image as PNG bytes so the browser can download it."""
    ok, buffer = cv2.imencode(".png", image)
    if not ok:
        raise OSError("OpenCV could not encode this image as PNG.")
    return buffer.tobytes()


def sample_image_bytes() -> bytes:
    """Return the built-in sample image, creating it if it does not exist."""
    if not DEFAULT_IMAGE.is_file():
        write_image(DEFAULT_IMAGE, create_sample_photo())
    return DEFAULT_IMAGE.read_bytes()


def to_rgb(image: np.ndarray) -> np.ndarray:
    """Convert an OpenCV BGR or grayscale image to RGB for st.image."""
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def clean_name(filename: str) -> str:
    """Turn an uploaded file name into a safe folder name."""
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(filename).stem).strip("_")
    return stem or "image"


def run_transformations(image_bytes: bytes, tx: int, ty: int) -> dict:
    """Apply the seven transformations and build comparison sheets for both modes."""
    colour = decode_image(image_bytes)
    grayscale = cv2.cvtColor(colour, cv2.COLOR_BGR2GRAY)
    colour_results = build_transformations(colour, tx, ty)
    gray_results = build_transformations(grayscale, tx, ty)
    return {
        "original": {"Colour": colour, "Grayscale": grayscale},
        "transformed": {
            "Colour": colour_results,
            "Grayscale": gray_results,
        },
        "sheets": {
            "Colour": build_comparison_sheet(colour, colour_results, "Colour", tx, ty),
            "Grayscale": build_comparison_sheet(grayscale, gray_results, "Grayscale", tx, ty),
        },
    }


def save_results(transformed: dict, sheets: dict, folder: Path) -> int:
    """Save every transformed image and both comparison sheets under folder."""
    count = 0
    for mode, results in transformed.items():
        for result in results:
            write_image(folder / mode.lower() / result.filename, result.image)
            count += 1
    for mode, sheet in sheets.items():
        write_image(folder / f"comparison_{mode.lower()}.png", sheet)
        count += 1
    return count


def build_zip_bytes(transformed: dict, sheets: dict) -> bytes:
    """Bundle all 14 transformed PNGs and both comparison sheets into a ZIP."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        for mode, results in transformed.items():
            for result in results:
                archive.writestr(f"{mode.lower()}/{result.filename}", encode_png(result.image))
        for mode, sheet in sheets.items():
            archive.writestr(f"comparison_{mode.lower()}.png", encode_png(sheet))
    return buffer.getvalue()


def pretty_title(result: TransformResult) -> str:
    """Show 'Rotate 45 deg CCW' as 'Rotate 45° CCW'."""
    return result.title.replace(" deg ", "° ")


def pretty_detail(detail: str) -> str:
    """Show '792 x 792 px - expanded canvas' as '792 × 792 px · expanded canvas'."""
    return detail.replace(" x ", " × ").replace(" - ", " · ")


def format_size(image: np.ndarray) -> str:
    height, width = image.shape[:2]
    return f"{width} × {height} px"


def show_folder(folder: Path) -> str:
    """Show the output folder relative to the project when possible."""
    try:
        return folder.resolve().relative_to(BASE_DIR).as_posix()
    except ValueError:
        return str(folder)


def show_gallery(original: np.ndarray, results: list[TransformResult], mode: str) -> None:
    """Show the original image and all seven results in rows of four cards."""
    cards = [
        ("Original", format_size(original), original, f"original_{mode.lower()}.png")
    ]
    for result in results:
        cards.append(
            (
                pretty_title(result),
                pretty_detail(result.detail),
                result.image,
                result.filename,
            )
        )

    for start in range(0, len(cards), 4):
        columns = st.columns(4, gap="medium")
        for column, (title, detail, image, filename) in zip(columns, cards[start : start + 4]):
            with column:
                with st.container(border=True):
                    st.image(to_rgb(image), width="stretch")
                    st.markdown(f"**{title}**")
                    st.caption(detail)
                    st.download_button(
                        "Download PNG",
                        data=encode_png(image),
                        file_name=filename,
                        mime="image/png",
                        key=f"download_{mode}_{filename}",
                        width="stretch",
                    )


# ---------------------------------------------------------------------------
# Page setup and sidebar inputs
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Geometric Image Transformations",
    page_icon="🖼️",
    layout="wide",
)

st.title("Geometric Image Transformations")
st.write(
    "Lab Exercise 3 · OpenCV + Streamlit. Choose an image, set the translation "
    "distance, and compare the original with every transformed result in colour "
    "and grayscale."
)

with st.sidebar:
    st.header("Settings")
    uploaded = st.file_uploader(
        "Choose an image",
        type=ALLOWED_TYPES,
        help="PNG, JPG, JPEG, BMP, TIFF or WebP. Leave empty to use the built-in sample image.",
    )
    tx = st.number_input(
        "Horizontal shift, tx (pixels)",
        value=DEFAULT_TX,
        step=5,
        format="%d",
        help="Positive moves the image right, negative moves it left.",
    )
    ty = st.number_input(
        "Vertical shift, ty (pixels)",
        value=DEFAULT_TY,
        step=5,
        format="%d",
        help="Positive moves the image down, negative moves it up.",
    )
    st.caption(
        "Scaling: 50%, 150% and 200%.\n\n"
        "Rotation: 45°, 90° and 180° counter-clockwise about the centre."
    )

# Use the uploaded image when one is provided, otherwise use the sample image.
if uploaded is not None:
    source_name = clean_name(uploaded.name)
    image_bytes = uploaded.getvalue()
    image_label = uploaded.name
else:
    source_name = SAMPLE_NAME
    image_bytes = sample_image_bytes()
    image_label = "sample_photo.png (built-in sample)"

tx, ty = int(tx), int(ty)

try:
    payload = run_transformations(image_bytes, tx, ty)
except (ValueError, OSError) as exc:
    st.error(str(exc))
    st.info(
        "Upload a valid PNG, JPG, JPEG, BMP, TIFF or WebP image, or remove the "
        "uploaded file to use the built-in sample image."
    )
    st.stop()

original = payload["original"]
transformed = payload["transformed"]
sheets = payload["sheets"]
output_folder = DEFAULT_OUTPUT_DIR / source_name

st.write(
    f"**Image:** {image_label} ({format_size(original['Colour'])})  \n"
    f"**Translation:** tx = {tx:+d} px, ty = {ty:+d} px"
)

save_column, zip_column, note_column = st.columns([1, 1, 2.5], vertical_alignment="center")
with save_column:
    save_clicked = st.button("Save all results", type="primary", width="stretch")
with zip_column:
    st.download_button(
        "Download all (ZIP)",
        data=build_zip_bytes(transformed, sheets),
        file_name=f"{source_name}_transformations.zip",
        mime="application/zip",
        width="stretch",
    )
with note_column:
    st.caption(
        f"Saves 14 transformed PNGs + 2 comparison sheets to "
        f"`{show_folder(output_folder)}/`."
    )

if save_clicked:
    try:
        saved = save_results(transformed, sheets, output_folder)
        st.success(
            f"Saved {saved} PNG files (14 transformed + 2 comparison sheets) to "
            f"`{show_folder(output_folder)}/`."
        )
    except OSError as exc:
        st.error(f"Could not save the results: {exc}")

# ---------------------------------------------------------------------------
# Results: colour and grayscale tabs (original + all seven transformations)
# ---------------------------------------------------------------------------
tab_colour, tab_grayscale = st.tabs(["Colour images", "Grayscale images"])

with tab_colour:
    st.caption("Original colour image followed by the seven transformed images.")
    show_gallery(original["Colour"], transformed["Colour"], "Colour")
    with st.expander("View / download full comparison sheet (Colour)"):
        st.image(to_rgb(sheets["Colour"]), width="stretch")
        st.download_button(
            "Download comparison_colour.png",
            data=encode_png(sheets["Colour"]),
            file_name="comparison_colour.png",
            mime="image/png",
            key="download_sheet_colour",
        )

with tab_grayscale:
    st.caption("The same seven transformations applied to the grayscale image.")
    show_gallery(original["Grayscale"], transformed["Grayscale"], "Grayscale")
    with st.expander("View / download full comparison sheet (Grayscale)"):
        st.image(to_rgb(sheets["Grayscale"]), width="stretch")
        st.download_button(
            "Download comparison_grayscale.png",
            data=encode_png(sheets["Grayscale"]),
            file_name="comparison_grayscale.png",
            mime="image/png",
            key="download_sheet_grayscale",
        )
