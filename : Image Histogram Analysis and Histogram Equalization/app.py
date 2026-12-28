# Application 5: Image Histogram Analysis and Histogram Equalization

# 1. Import libraries
import cv2
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="Histogram Equalization", layout="wide")


def load_image(file, flag):
    """2. Load an uploaded image using OpenCV."""
    data = np.frombuffer(file.getvalue(), np.uint8)
    return cv2.imdecode(data, flag)


def histogram(channel):
    """Frequency of each intensity value from 0 to 255."""
    return cv2.calcHist([channel], [0], None, [256], [0, 256]).ravel()


def plot_gray_histogram(image, title):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar(range(256), histogram(image), width=1, color="gray")
    ax.set(title=title, xlabel="Intensity (0-255)",
           ylabel="Pixel count", xlim=(0, 255))
    st.pyplot(fig)
    plt.close(fig)


def plot_colour_histogram(image_rgb, title):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for i, colour in enumerate(("red", "green", "blue")):
        ax.plot(histogram(image_rgb[:, :, i]), color=colour,
                label=colour.title())
    ax.set(title=title, xlabel="Intensity (0-255)",
           ylabel="Pixel count", xlim=(0, 255))
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)


def statistics(channel):
    return {
        "Mean brightness": float(channel.mean()),
        "Contrast (std. dev.)": float(channel.std()),
        "Minimum intensity": int(channel.min()),
        "Maximum intensity": int(channel.max()),
    }


def compare(name, original, enhanced):
    """Show a comparison table and a short analysis."""
    before, after = statistics(original), statistics(enhanced)
    st.subheader(name)
    st.table({
        "Measure": list(before),
        "Original": [f"{v:.2f}" for v in before.values()],
        "Equalized": [f"{v:.2f}" for v in after.values()],
    })

    old = before["Contrast (std. dev.)"]
    new = after["Contrast (std. dev.)"]
    if new > old:
        contrast = f"Contrast increased from {old:.2f} to {new:.2f}."
    else:
        contrast = (f"Contrast did not increase ({old:.2f} to {new:.2f}). "
                    "The original already used a wide range of intensities.")
    st.write(
        f"{contrast} Mean brightness changed from "
        f"{before['Mean brightness']:.2f} to {after['Mean brightness']:.2f}."
    )


st.title("Image Histogram Analysis and Histogram Equalization")

left, right = st.columns(2)
gray_file = left.file_uploader("Upload a grayscale image",
                               type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"])
colour_file = right.file_uploader("Upload a colour image",
                                  type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"])

if gray_file is None or colour_file is None:
    st.info("Upload both images to start the analysis.")
    st.stop()

# 2. Load images
gray = load_image(gray_file, cv2.IMREAD_GRAYSCALE)
colour_bgr = load_image(colour_file, cv2.IMREAD_COLOR)

if gray is None or colour_bgr is None:
    st.error("An image could not be read. Upload a valid image file.")
    st.stop()

colour_rgb = cv2.cvtColor(colour_bgr, cv2.COLOR_BGR2RGB)

# 4. Convert colour image to YCrCb
ycrcb = cv2.cvtColor(colour_bgr, cv2.COLOR_BGR2YCrCb)
y, cr, cb = cv2.split(ycrcb)

# 7. Equalize the grayscale image
gray_eq = cv2.equalizeHist(gray)

# 8. Equalize only the luminance (Y) channel to preserve colour
y_eq = cv2.equalizeHist(y)
colour_eq_rgb = cv2.cvtColor(cv2.merge((y_eq, cr, cb)), cv2.COLOR_YCrCb2RGB)

# 3 and 5-6. Original images and histograms
st.header("Original images and histograms")
left, right = st.columns(2)
with left:
    st.image(gray, caption="Original grayscale image")
    plot_gray_histogram(gray, "Original grayscale histogram")
with right:
    st.image(colour_rgb, caption="Original colour image")
    plot_colour_histogram(colour_rgb, "Original RGB histogram")

# 9-10. Enhanced images and histograms
st.header("Equalized images and histograms")
left, right = st.columns(2)
with left:
    st.image(gray_eq, caption="Equalized grayscale image")
    plot_gray_histogram(gray_eq, "Equalized grayscale histogram")
with right:
    st.image(colour_eq_rgb, caption="Equalized colour image")
    plot_colour_histogram(colour_eq_rgb, "Equalized RGB histogram")

# 11. Compare results
st.header("Comparative analysis")
left, right = st.columns(2)
with left:
    compare("Grayscale image", gray, gray_eq)
with right:
    # Measure the final colour image, after conversion back to RGB
    final_y = cv2.cvtColor(colour_eq_rgb, cv2.COLOR_RGB2YCrCb)[:, :, 0]
    compare("Colour image (luminance)", y, final_y)

# 12. Performance analysis
st.header("Performance analysis")
st.markdown("""
- **Contrast:** Equalization spreads frequently occurring intensities over a
  wider range, which helps most with low-contrast images.
- **Details:** Compare the images above for edges and regions that are easier
  to see after equalization.
- **Colour:** Only the Y channel is equalized, so Cr and Cb are kept. Some
  colours may still look different because of the brightness change and RGB clipping.
- **Limitations:** It can amplify noise and over-enhance bright or dark areas.
  A clearer image does not by itself mean better medical diagnosis.
""")
