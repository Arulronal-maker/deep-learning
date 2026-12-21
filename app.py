
import streamlit as st
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from io import BytesIO

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Digital Image Processing Simulator",
    page_icon="🖼️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# 2. CUSTOM CSS
# =====================================================

st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}
.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #17365d;
}
.subtitle {
    font-size: 16px;
    color: #64748b;
}
div[data-testid="stMetric"] {
    background: white;
    padding: 16px;
    border-radius: 12px;
    border: 1px solid #e2e8f0;
}
</style>
""", unsafe_allow_html=True)

# =====================================================
# 3. HEADER
# =====================================================

st.markdown(
    '<div class="main-title">Digital Image Processing Simulator</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Interactive image visualization, '
    'pixel analysis, sampling and quantization.</div>',
    unsafe_allow_html=True
)

st.divider()

# =====================================================
# 4. SIDEBAR
# =====================================================

st.sidebar.title("🖼️ Navigation")

st.sidebar.write("Select a processing module.")

module = st.sidebar.radio(
    "Choose Module",
    [
        "Dashboard",
        "Digital Image Viewer",
        "Bits & Bytes Analyzer",
        "Image Sampling",
        "Image Quantization"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Upload an image to explore the different "
    "digital image processing operations."
)

# =====================================================
# 5. IMAGE UPLOAD
# =====================================================

uploaded_file = st.file_uploader(
    "📤 Upload Your Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    try:
        image = Image.open(uploaded_file).convert("RGB")
        rgb_image = np.array(image)

        height, width, channels = rgb_image.shape

        total_pixels = width * height

        bits_per_pixel = channels * 8

        memory_bytes = rgb_image.nbytes

        memory_kb = memory_bytes / 1024

        memory_mb = memory_bytes / (1024 * 1024)

        gray_image = cv2.cvtColor(
            rgb_image,
            cv2.COLOR_RGB2GRAY
        )

        gray_memory = gray_image.nbytes

        st.success("Image uploaded successfully!")

        # =================================================
        # 6. IMAGE CONVERSION HELPER
        # =================================================

        def image_to_bytes(img, grayscale=False):
            if grayscale:
                output = Image.fromarray(img)
            else:
                output = Image.fromarray(img)

            buffer = BytesIO()
            output.save(buffer, format="PNG")
            return buffer.getvalue()

        # =================================================
        # 7. DASHBOARD
        # =================================================

        if module == "Dashboard":

            st.header("📊 Application Dashboard")

            st.write(
                "Welcome to the Digital Image Processing Simulator. "
                "Upload an image and explore the four major modules."
            )

            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Original Image")
                st.image(
                    rgb_image,
                    use_container_width=True
                )

            with col2:
                st.subheader("Grayscale Image")
                st.image(
                    gray_image,
                    clamp=True,
                    use_container_width=True
                )

            st.subheader("Image Overview")

            c1, c2, c3, c4 = st.columns(4)

            c1.metric("Width", f"{width} px")
            c2.metric("Height", f"{height} px")
            c3.metric("Total Pixels", f"{total_pixels:,}")
            c4.metric("Channels", channels)

            st.divider()

            st.subheader("Available Processing Modules")

            col1, col2 = st.columns(2)

            with col1:
                st.info(
                    "**1. Digital Image Viewer**\n\n"
                    "Display original RGB and grayscale images "
                    "and inspect pixel values."
                )

                st.info(
                    "**2. Bits & Bytes Analyzer**\n\n"
                    "Calculate image dimensions, bits per pixel "
                    "and memory consumption."
                )

            with col2:
                st.info(
                    "**3. Image Sampling**\n\n"
                    "Reduce spatial resolution using different "
                    "sampling factors."
                )

                st.info(
                    "**4. Image Quantization**\n\n"
                    "Reduce grayscale intensity levels and "
                    "compare image quality."
                )

        # =================================================
        # 8. MODULE 1: DIGITAL IMAGE VIEWER
        # =================================================

        elif module == "Digital Image Viewer":

            st.header("🖼️ Module 1: Digital Image Viewer")

            st.write(
                "View the uploaded image in RGB and grayscale formats."
            )

            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Original RGB Image")

                st.image(
                    rgb_image,
                    caption="Original RGB Image",
                    use_container_width=True
                )

            with col2:
                st.subheader("Grayscale Image")

                st.image(
                    gray_image,
                    caption="Grayscale Image",
                    clamp=True,
                    use_container_width=True
                )

            st.divider()

            st.subheader("Image Dimensions")

            c1, c2, c3 = st.columns(3)

            c1.metric("Width", f"{width} pixels")
            c2.metric("Height", f"{height} pixels")
            c3.metric("Total Pixels", f"{total_pixels:,}")

            st.divider()

            st.subheader("Individual Pixel Inspection")

            col1, col2 = st.columns(2)

            with col1:
                row = st.number_input(
                    "Select Pixel Row",
                    min_value=0,
                    max_value=height - 1,
                    value=0,
                    step=1,
                    key="viewer_row"
                )

            with col2:
                column = st.number_input(
                    "Select Pixel Column",
                    min_value=0,
                    max_value=width - 1,
                    value=0,
                    step=1,
                    key="viewer_column"
                )

            pixel_rgb = rgb_image[int(row), int(column)]

            pixel_gray = gray_image[int(row), int(column)]

            c1, c2 = st.columns(2)

            with c1:
                st.write("RGB Pixel Value")
                st.code(str(pixel_rgb.tolist()))

            with c2:
                st.write("Grayscale Pixel Value")
                st.code(str(int(pixel_gray)))

            st.subheader("Pixel Colour Preview")

            color = tuple(int(x) for x in pixel_rgb)

            st.markdown(
                f"""
                <div style="
                    width:100px;
                    height:70px;
                    background-color:rgb{color};
                    border-radius:10px;
                    border:1px solid #777;">
                </div>
                """,
                unsafe_allow_html=True
            )

            st.download_button(
                "⬇️ Download Grayscale Image",
                data=image_to_bytes(gray_image, True),
                file_name="grayscale_image.png",
                mime="image/png"
            )

        # =================================================
        # 9. MODULE 2: BITS AND BYTES ANALYZER
        # =================================================

        elif module == "Bits & Bytes Analyzer":

            st.header("💾 Module 2: Bits & Bytes Analyzer")

            st.write(
                "Analyse image dimensions, pixel count, "
                "bits per pixel and memory requirements."
            )

            st.subheader("Image Information")

            c1, c2, c3 = st.columns(3)

            c1.metric("Width", f"{width} px")
            c2.metric("Height", f"{height} px")
            c3.metric("Total Pixels", f"{total_pixels:,}")

            st.divider()

            st.subheader("RGB Image Memory Analysis")

            c1, c2, c3, c4 = st.columns(4)

            c1.metric("Bits Per Pixel", "24 bits")
            c2.metric("Memory (Bytes)", f"{memory_bytes:,}")
            c3.metric("Memory (KB)", f"{memory_kb:.2f}")
            c4.metric("Memory (MB)", f"{memory_mb:.4f}")

            st.write(
                "Formula: Width × Height × Channels × "
                "Bits per channel"
            )

            st.latex(
                r"Memory = W \\times H \\times 3 \\times 8"
            )

            st.divider()

            st.subheader("RGB vs Grayscale Memory Comparison")

            comparison_data = {
                "Property": [
                    "Width",
                    "Height",
                    "Total Pixels",
                    "Channels",
                    "Bits Per Pixel",
                    "Memory (Bytes)",
                    "Memory (KB)"
                ],
                "RGB Image": [
                    width,
                    height,
                    total_pixels,
                    3,
                    24,
                    memory_bytes,
                    round(memory_kb, 2)
                ],
                "Grayscale Image": [
                    width,
                    height,
                    total_pixels,
                    1,
                    8,
                    gray_memory,
                    round(gray_memory / 1024, 2)
                ]
            }

            st.table(comparison_data)

            st.info(
                "Memory calculations represent raw, uncompressed "
                "pixel data. They do not represent the compressed "
                "JPG or PNG file size."
            )

            st.divider()

            st.subheader("Individual Pixel Analysis")

            row = st.number_input(
                "Pixel Row",
                min_value=0,
                max_value=height - 1,
                value=0,
                key="bits_row"
            )

            column = st.number_input(
                "Pixel Column",
                min_value=0,
                max_value=width - 1,
                value=0,
                key="bits_column"
            )

            pixel = rgb_image[int(row), int(column)]

            st.write("Red:", int(pixel[0]))
            st.write("Green:", int(pixel[1]))
            st.write("Blue:", int(pixel[2]))

            st.write(
                "Binary RGB Values:",
                [
                    format(int(value), "08b")
                    for value in pixel
                ]
            )

        # =================================================
        # 10. MODULE 3: IMAGE SAMPLING
        # =================================================

        elif module == "Image Sampling":

            st.header("📉 Module 3: Image Sampling")

            st.write(
                "Image sampling reduces spatial resolution "
                "by selecting pixels at regular intervals."
            )

            factor = st.selectbox(
                "Choose Sampling Factor",
                [2, 4, 8]
            )

            sampled_image = rgb_image[::factor, ::factor]

            new_height, new_width, _ = sampled_image.shape

            sampled_pixels = new_height * new_width

            st.divider()

            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Original Image")

                st.image(
                    rgb_image,
                    use_container_width=True
                )

                st.write(f"Width: {width}")
                st.write(f"Height: {height}")
                st.write(f"Pixels: {total_pixels:,}")

            with col2:
                st.subheader(
                    f"Sampled Image (Factor {factor})"
                )

                st.image(
                    sampled_image,
                    use_container_width=True
                )

                st.write(f"Width: {new_width}")
                st.write(f"Height: {new_height}")
                st.write(f"Pixels: {sampled_pixels:,}")

            st.divider()

            st.subheader("Sampling Analysis")

            pixel_reduction = (
                (total_pixels - sampled_pixels)
                / total_pixels
            ) * 100

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Original Pixels",
                f"{total_pixels:,}"
            )

            c2.metric(
                "Sampled Pixels",
                f"{sampled_pixels:,}"
            )

            c3.metric(
                "Pixel Reduction",
                f"{pixel_reduction:.2f}%"
            )

            st.write(
                "Sampling selects one pixel for every "
                f"{factor} pixels along each dimension."
            )

            st.latex(
                r"New\ Width \\approx \\frac{W}{S}"
            )

            st.latex(
                r"New\ Height \\approx \\frac{H}{S}"
            )

            st.latex(
                r"New\ Pixel\ Count = "
                r"New\ Width \\times New\ Height"
            )

            st.download_button(
                "⬇️ Download Sampled Image",
                data=image_to_bytes(sampled_image),
                file_name="sampled_image.png",
                mime="image/png"
            )

        # =================================================
        # 11. MODULE 4: IMAGE QUANTIZATION
        # =================================================

        elif module == "Image Quantization":

            st.header("🎚️ Module 4: Image Quantization")

            st.write(
                "Quantization reduces the number of "
                "available grayscale intensity levels."
            )

            levels = st.selectbox(
                "Select Intensity Levels",
                [2, 4, 8, 16]
            )

            # Quantization operation
            step_size = 256 / levels

            quantized_image = (
                np.floor(gray_image / step_size)
                * step_size
            ).astype(np.uint8)

            st.divider()

            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Original Grayscale")

                st.image(
                    gray_image,
                    clamp=True,
                    use_container_width=True
                )

            with col2:
                st.subheader(
                    f"Quantized Image ({levels} Levels)"
                )

                st.image(
                    quantized_image,
                    clamp=True,
                    use_container_width=True
                )

            st.divider()

            st.subheader("Quantization Analysis")

            c1, c2, c3 = st.columns(3)

            c1.metric("Original Levels", "256")

            c2.metric("Selected Levels", levels)

            bits_required = int(np.log2(levels))

            c3.metric(
                "Bits Required",
                f"{bits_required} bits"
            )

            st.write("Quantization Formula:")

            st.latex(
                r"Q(x) = "
                r"\\left\\lfloor "
                r"\\frac{x}{256/L} "
                r"\\right\\rfloor "
                r"\\times \\frac{256}{L}"
            )

            st.write(
                "Where L represents the selected "
                "number of intensity levels."
            )

            unique_values = np.unique(quantized_image)

            st.write("Available intensity values:")

            st.code(str(unique_values.tolist()))

            st.write(
                f"Actual unique intensity levels: "
                f"{len(unique_values)}"
            )

            st.divider()

            st.subheader("Intensity Histogram")

            fig, ax = plt.subplots(figsize=(10, 4))

            ax.hist(
                gray_image.flatten(),
                bins=256,
                range=(0, 256)
            )

            ax.set_title("Original Grayscale Histogram")
            ax.set_xlabel("Intensity Value")
            ax.set_ylabel("Pixel Frequency")

            st.pyplot(fig)
            plt.close(fig)

            fig2, ax2 = plt.subplots(figsize=(10, 4))

            ax2.hist(
                quantized_image.flatten(),
                bins=256,
                range=(0, 256)
            )

            ax2.set_title("Quantized Image Histogram")
            ax2.set_xlabel("Intensity Value")
            ax2.set_ylabel("Pixel Frequency")

            st.pyplot(fig2)
            plt.close(fig2)

            st.download_button(
                "⬇️ Download Quantized Image",
                data=image_to_bytes(quantized_image, True),
                file_name="quantized_image.png",
                mime="image/png"
            )

    except Exception as error:
        st.error(f"An error occurred: {error}")

else:

    st.info(
        "👆 Please upload a JPG or PNG image "
        "to start using the simulator."
    )

    st.subheader("Application Modules")

    col1, col2 = st.columns(2)

    with col1:
        st.info("🖼️ **Module 1:** Digital Image Viewer")
        st.info("💾 **Module 2:** Bits & Bytes Analyzer")

    with col2:
        st.info("📉 **Module 3:** Image Sampling")
        st.info("🎚️ **Module 4:** Image Quantization")

# =====================================================
# 12. FOOTER
# =====================================================

st.divider()

st.caption(
    "Digital Image Processing Simulator | "
    "Developed using Python, Streamlit, OpenCV, "
    "NumPy, Pillow and Matplotlib."
)
