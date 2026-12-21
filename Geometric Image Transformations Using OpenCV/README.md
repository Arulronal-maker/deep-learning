# Lab Exercise 3 - Geometric Image Transformations Using OpenCV

**Application:** Image Editing and Photo Adjustment System

A Python + OpenCV application that edits a photograph by resizing, repositioning
and rotating it. Every geometric operation is applied to **both** the colour
image and its grayscale version, and every result is displayed for comparison
and saved as a separate full-resolution file.

The project includes **two front ends that share the same OpenCV code**:

| Version | Best for | Start it with |
|---|---|---|
| **Streamlit web app** (new) | Running from **Visual Studio / VS Code** with F5, uploading photos in the browser, side-by-side comparison and one-click downloads | `python run_streamlit.py` or `python -m streamlit run streamlit_app.py` |
| **Desktop OpenCV app** (`geometric_transformations.py`) | Command-line processing and native OpenCV preview windows | `python geometric_transformations.py` |

![Colour comparison sheet](outputs/comparison_colour.png)

## Quick start - run the Streamlit app from Visual Studio

1. Install the Python dependencies once (in the same interpreter Visual Studio
   uses):

   ```powershell
   python -m pip install -r requirements.txt
   ```

2. In Visual Studio choose **File > Open > Folder...** and select this project
   folder (`ex3`). Make sure the Python environment shown on the toolbar has
   `streamlit` and `opencv-python` installed (see
   [Section 4.1](#41-streamlit-web-app)).
3. In **Solution Explorer**, right-click **`run_streamlit.py`** and choose
   **Set as Startup Item** (or pick the *Streamlit: Photo Studio
   (run_streamlit.py)* configuration from `.vs/launch.vs.json`), then press
   **F5** (or **Ctrl+F5**).
4. Visual Studio runs `run_streamlit.py`, Streamlit starts, your browser opens
   `http://localhost:8501`, and the Photo Studio page appears. Keep the Visual
   Studio run session open while you use the page; press **Shift+F5** (or close
   the terminal) to stop it.

## 1. Aim

To develop an image editing application using OpenCV that performs scaling,
translation and rotation about the centre on colour and grayscale images,
displays the original alongside all transformed images, and saves each
transformed image separately.

## 2. Files

| File | Purpose |
|---|---|
| `geometric_transformations.py` | Core OpenCV transformations, comparison sheets, saving, preview windows, CLI, and sample image generator. |
| `streamlit_app.py` | Streamlit web interface (upload photos, adjust `tx`/`ty`, view galleries & comparison sheets, save files or download ZIP). |
| `run_streamlit.py` | Launcher script so Visual Studio / VS Code can run the Streamlit app with **F5**. |
| `.streamlit/config.toml` | Streamlit theme, upload limit, and browser settings. |
| `.vs/launch.vs.json` | Visual Studio launch configuration for `run_streamlit.py`. |
| `input/sample_photo.png` | 640 x 480 synthetic studio sample photograph used when no `--image` is supplied. |
| `outputs/colour/` | Seven full-resolution transformed colour images (`01_`–`07_`). |
| `outputs/grayscale/` | Seven full-resolution transformed grayscale images (`01_`–`07_`). |
| `outputs/comparison_colour.png` | Labelled comparison sheet: original + all seven colour results. |
| `outputs/comparison_grayscale.png` | Labelled comparison sheet: original + all seven grayscale results. |
| `requirements.txt` | Python dependencies (`numpy`, `opencv-python`, `streamlit`). |

## 3. Setup

Python 3.10 or newer is recommended. From the project folder:

```powershell
python -m pip install -r requirements.txt
```

The program was tested with Python 3.14, OpenCV 5.1.0 and NumPy 2.5.5.
Tkinter (bundled with normal Python installs on Windows) is used only to read
the desktop resolution for sizing the preview window; a fallback is used if it
is unavailable.

## 4. Running the Application

### 4.1 Streamlit web app

```powershell
# Start via the launcher script
python run_streamlit.py

# Or start directly with Streamlit
python -m streamlit run streamlit_app.py
```

Open `http://localhost:8501` to upload your own image (or use the built-in
sample), adjust `tx` and `ty`, compare colour and grayscale galleries, view or
download the full comparison sheets, save all 16 PNGs (14 transformed + 2
comparison sheets) to `outputs/`, or download them as a single ZIP archive.

### 4.2 Desktop OpenCV app (CLI)

```powershell
# 1. Default run: sample photo, tx = +80 px, ty = +50 px, save + show windows
python geometric_transformations.py

# 2. Edit your own photograph and choose custom shift distances
python geometric_transformations.py --image "C:\photos\customer.jpg" --tx -60 --ty 35

# 3. Save the results without opening preview windows (useful for headless PCs)
python geometric_transformations.py --image "C:\photos\customer.jpg" --no-display

# 4. Show the command-line help
python geometric_transformations.py --help
```

| Option | Default | Description |
|---|---|---|
| `--image PATH` | `input/sample_photo.png` | Input photograph (PNG, JPG, BMP, TIFF, ...). Grayscale inputs are also accepted. |
| `--tx PIXELS` | `+80` | Horizontal translation: positive moves right, negative moves left. |
| `--ty PIXELS` | `+50` | Vertical translation: positive moves down, negative moves up. |
| `--output-dir DIR` | `outputs` | Folder for all transformed files and comparison sheets. |
| `--no-display` | off | Skip HighGUI windows; save files only. |

If `input/sample_photo.png` is missing, it is generated automatically so the
program always has something to process.

### Preview windows

For each mode the application opens a resizable OpenCV HighGUI window titled
`Original + All Transformations - Colour` and then
`Original + All Transformations - Grayscale`. Each window shows the original
image and all seven results in one 4 x 2 grid. The window is scaled to fit the
desktop. Press **any key** in the window to move from Colour to Grayscale, and
again to close. The full-size sheets remain available in `outputs/`.

## 5. Transformations Implemented

All three operations are implemented as reusable functions in
`geometric_transformations.py`.

### 5.1 Scaling - `scale_image(image, percent)`

| Scale | Interpolation used | Sample result (from 640 x 480) |
|---|---|---|
| 50 % | `cv2.INTER_AREA` (best for shrinking) | 320 x 240 px |
| 150 % | `cv2.INTER_CUBIC` (sharper enlargement) | 960 x 720 px |
| 200 % | `cv2.INTER_CUBIC` | 1280 x 960 px |

`cv2.resize` receives explicit, rounded output dimensions
`(round(width * factor), round(height * factor))`, so width and height are both
scaled by the requested percentage.

### 5.2 Translation - `translate_image(image, tx, ty)`

The image is shifted with an affine warp using the 2 x 3 matrix

```text
[ 1  0  tx ]
[ 0  1  ty ]
```

built as `np.float32` and applied with `cv2.warpAffine`. The canvas size is
unchanged. Positive `tx` moves the picture right, positive `ty` moves it down,
and the newly exposed area is filled with black (`BORDER_CONSTANT`, value 0).
Negative values move left/up. The distances are supplied by the user through
`--tx` and `--ty`.

### 5.3 Rotation - `rotate_image(image, angle)`

Rotation is performed with `cv2.getRotationMatrix2D(centre, angle, 1.0)`
followed by `cv2.warpAffine`. In OpenCV a positive angle is
**counter-clockwise**.

- The centre is the true pixel-grid centre `((width - 1) / 2, (height - 1) / 2)`.
- After building the rotation matrix, the four corners are rotated to find the
  exact bounding box. The matrix translation is adjusted so the complete
  rotated image sits in the centre of that canvas.
- For 45 degrees the canvas grows (for the sample, 792 x 792 px) so no corners
  are cut off.
- For 90 degrees the canvas becomes 480 x 640 px (width and height swap) and
  the result is pixel-identical to `cv2.rotate(..., ROTATE_90_COUNTERCLOCKWISE)`.
- For 180 degrees the canvas stays 640 x 480 px and the result is pixel-identical
  to `cv2.rotate(..., ROTATE_180)`.

### 5.4 Grayscale version

The grayscale image is produced from the loaded colour image with
`cv2.cvtColor(colour, cv2.COLOR_BGR2GRAY)`. The same functions are then called
on it, so the geometry of each colour result and its grayscale counterpart is
identical.

## 6. Output Files

Running with the default sample produces:

```text
outputs/
├── colour/
│   ├── 01_scale_50.png                     320 x 240
│   ├── 02_scale_150.png                    960 x 720
│   ├── 03_scale_200.png                   1280 x 960
│   ├── 04_translate_tx+80_ty+50.png        640 x 480
│   ├── 05_rotate_45.png                    792 x 792
│   ├── 06_rotate_90.png                    480 x 640
│   └── 07_rotate_180.png                   640 x 480
├── grayscale/
│   └── ... same seven file names and dimensions ...
├── comparison_colour.png                  1518 x 800
└── comparison_grayscale.png               1518 x 800
```

- Each transformation is saved in its **own file** (14 transformed files in
  total).
- Colour results and grayscale results are kept in separate folders.
- The translation filenames include `tx` and `ty` so different runs with
  different shifts do not overwrite each other's translation outputs.
- PNG is used because it is lossless; JPEG/BMP inputs are converted
  automatically.

The comparison sheet places the original in the first panel (highlighted) and
the seven transformations in this order:

```text
Original        | Scale 50%       | Scale 150%      | Scale 200%
Translation     | Rotate 45 deg   | Rotate 90 deg   | Rotate 180 deg
```

Thumbnails are fitted to equal panels for readability, while each caption
prints the real pixel dimensions. The full-resolution results are in the
`colour/` and `grayscale/` folders.

## 7. Results and Observations

1. **Scaling** changes only the width and height of the image; the content is
   not cropped. Halving both dimensions gives 25 % of the original pixel count,
   while 200 % gives four times as many pixels. Enlarged images show smoother
   edges and some softening because new pixels are interpolated.
2. **Translation** moves the whole picture without altering its size or
   orientation. The shifted region keeps its original pixel values exactly,
   while a black strip of `|tx|` columns and `|ty|` rows appears on the side
   opposite to the movement.
3. **Rotation** is counter-clockwise around the centre. The balloon (left),
   sun (right) and `TOP` badge make the direction easy to verify:
   - 45 deg: the picture becomes a diamond inside a larger square canvas;
   - 90 deg: the sun moves to the upper-left and the colour swatches move to the
     lower-right strip; the canvas becomes portrait;
   - 180 deg: the `TOP` badge and `PHOTO STUDIO` text are upside-down, the sun
     moves to the bottom-left and the swatches to the top-right.
4. Applying 90 deg rotation twice gives exactly the 180 deg result, and
   applying 180 deg twice returns the exact original image.
5. The colour and grayscale sheets have identical layouts and dimensions.
   Grayscale conversion removes hue/saturation information (for example, warm
   sun colours and green grass become different brightness levels), but none of
   the geometric transformations depend on colour.

## 8. How the Requirements Are Met

| Lab requirement | Where it is implemented |
|---|---|
| 1. Scale colour and grayscale images to 50 %, 150 %, 200 % | `scale_image`, called via `build_transformations` for both modes. |
| 2. Translate horizontally and vertically by specified pixels | `translate_image` with `--tx` and `--ty` arguments. |
| 3. Rotate 45, 90 and 180 degrees about the centre | `rotate_image` using `cv2.getRotationMatrix2D`. |
| 4. Display original and all transformed images for comparison | `build_comparison_sheet` + `display_results` using `cv2.imshow`. |
| 5. Save transformed images in separate files | `process_image` + `write_image`; 7 files per mode. |
