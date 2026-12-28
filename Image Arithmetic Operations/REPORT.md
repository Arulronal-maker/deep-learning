# Exercise 4: Image Arithmetic Operations
## Application: Medical Image Enhancement and Comparison System

**Objective:** Compare two chest X-rays of the same patient captured at different stages of treatment by applying OpenCV addition, subtraction and weighted blending to grayscale and colour-format images, display the results, and analyse the resulting pixel-intensity changes.

---

## 1. Input Medical Images (Step 1)

The two input images are frontal chest X-rays of the same patient from a published case of salt-water aspiration:

- **Image 1 — before treatment:** acute pulmonary edema due to salt-water aspiration.
- **Image 2 — after treatment:** resolution of the pulmonary edema 48 hours after treatment.

Both images were loaded and verified successfully with OpenCV.

| Property | Image 1 | Image 2 |
|---|---|---|
| Local file | `input/before_treatment.png` | `input/after_treatment.png` |
| Treatment stage | Before treatment | After treatment (48 hours later) |
| Dimensions (height × width) | 480 × 480 pixels | 480 × 480 pixels |
| Stored format | 8-bit single-channel grayscale PNG | 8-bit single-channel grayscale PNG |
| Stored minimum / maximum | 14 / 255 | 0 / 255 |
| Mean pixel intensity | 166.54 | 137.49 |

| Image 1: Before treatment | Image 2: After treatment |
|---|---|
| ![Before treatment](input/before_treatment.png) | ![After treatment](input/after_treatment.png) |

**Source and attribution:** "Salt water aspiration syndrome chest x-ray, before treatment.png" and "Salt water aspiration syndrome chest x-ray, after treatment.png", Wikimedia Commons, author **Dr. Terence McManus**, source [Eurorad case 4650](https://www.eurorad.org/case/4650), licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The local input files are unmodified copies downloaded from Wikimedia Commons. The derived result images in `outputs/` are adaptations of these files and are likewise shared under CC BY-SA 4.0 with the attribution above.

---

## 2. Preprocessing (Step 2)

1. Both images were read with OpenCV and checked for successful loading.
2. Their dimensions and formats were inspected: both are 480 × 480, 8-bit, single-channel grayscale PNG files.
3. Both images were passed through `cv2.resize` using the minimum common width and height (480 × 480). Since the inputs already had identical dimensions, no resampling change occurred.
4. Three-channel BGR copies were prepared with `cv2.IMREAD_COLOR` and retained for the colour-format arithmetic operations.
5. Grayscale copies were produced from those three-channel images with `cv2.cvtColor(..., cv2.COLOR_BGR2GRAY)`.

**Important note on the colour path:** the source radiographs are inherently monochrome. The "colour" inputs are therefore valid three-channel BGR arrays in which **B = G = R** at every pixel. Consequently, colour addition, subtraction and blending are numerically identical to the grayscale results, while the outputs remain three-channel images. For genuinely coloured images, OpenCV would apply the same arithmetic independently to the blue, green and red channels.

---

## 3. Operations Applied (Steps 3–5)

| Operation | Grayscale call | Colour call | Formula / weights | Saturation rule for `uint8` |
|---|---|---|---|---|
| Addition | `cv2.add(gray1, gray2)` | `cv2.add(color1, color2)` | Image 1 + Image 2 | Values above 255 are clipped to 255 |
| Subtraction | `cv2.subtract(gray1, gray2)` | `cv2.subtract(color1, color2)` | Image 1 − Image 2 | Negative values are clipped to 0 |
| Blending | `cv2.addWeighted(gray1, w1, gray2, w2, 0)` | `cv2.addWeighted(color1, w1, color2, w2, 0)` | `w1·Image 1 + w2·Image 2`; weights (0.5, 0.5), (0.7, 0.3), (0.3, 0.7) | Output stays within 0–255 when `w1 + w2 = 1` |

OpenCV's saturating arithmetic is essential here: ordinary NumPy `+` or `−` on `uint8` arrays wraps around modulo 256, which would turn bright overflows dark and negative differences into large positive values.

---

## 4. Resultant Images and Visual Analysis

### 4.1 Complete Result Display (Step 6)

![Step 6 result panel](outputs/step6_result_panel.png)

*Figure 1. Single display panel containing the eight required images: Original Image 1, Original Image 2, Grayscale Addition, Grayscale Subtraction, Grayscale Blending, Colour Addition, Colour Subtraction and Colour Blending. The colour blend shown here uses equal weights (0.5 / 0.5).*

Because the inputs are monochrome, each colour result in the bottom row looks the same as its grayscale counterpart and has the same mean intensity. Values printed on the panels are mean intensities on the 0–255 scale.

### 4.2 Image Addition (Step 3)

| Grayscale addition | Colour addition (BGR) |
|---|---|
| ![Grayscale addition](outputs/grayscale_addition.png) | ![Colour addition](outputs/colour_addition.png) |

**Observed changes:**

- Addition **increases pixel intensity**: the mean rises from 166.54 (Image 1) and 137.49 (Image 2) to **225.58**, an increase of +59.04 and +88.09 gray levels respectively.
- The unclipped sum of the two original means would be 304.03, which exceeds the 8-bit maximum. Saturating addition therefore discards an average of about **78.45 gray levels per pixel**.
- **150,892 of 230,400 pixels (65.49%) reach the maximum intensity of 255.** Only 2,087 pixels in Image 1 and 2 pixels in Image 2 were already at 255, so almost all saturation is created by the addition.
- **Spatially**, saturation is concentrated in the brighter parts of the radiograph. Across a 3 × 3 grid of equal image zones, the entire bottom third is saturated (100% of pixels at 255 in each column), the middle third is 66.9–80.8% saturated, and the top third is 19.3–30.3% saturated. The bottom third includes the lower chest wall, diaphragm region and upper abdomen; the central mediastinum and spine are also washed out.
- **Visual appearance:** the sum is markedly over-exposed. Large white regions lose all internal contrast; only the darker, air-filled lung fields in the upper and middle zones remain distinguishable, and even their rib and vascular detail is faint. Colour addition is visually and numerically identical because B = G = R.

### 4.3 Image Subtraction (Step 4)

| Grayscale subtraction (Image 1 − Image 2) | Colour subtraction (BGR) |
|---|---|
| ![Grayscale subtraction](outputs/grayscale_subtraction.png) | ![Colour subtraction](outputs/colour_subtraction.png) |

**Observed changes:**

- Subtraction **strongly decreases pixel intensity**: the mean falls to **33.06**, which is 133.48 lower than Image 1 and 104.43 lower than Image 2. This is expected because the operation keeps only the amount by which Image 1 is brighter than Image 2.
- **186,290 pixels (80.86%)** have a positive difference (Image 1 > Image 2) and therefore retain a non-zero value.
- **44,110 pixels (19.14%) are zero** in the result. Of these, **42,248 pixels (18.34%) are negative-clipped**: Image 2 is brighter than Image 1 at those locations (`Img1 < Img2`), so OpenCV clips the negative result to 0. The remaining 1,862 zero pixels (0.81%) occur where the two images have equal intensity.
- **Spatially**, negative clipping is strongest in the upper third of the image: 28.6–39.1% of pixels per column are clipped there, compared with 17.2–23.8% in the middle third and only 0.2–5.5% in the bottom third. Visually, the clipped-to-black areas are the upper chest, shoulders and peripheral soft tissues, together with any other region where the after-treatment image is equal or brighter.
- **Bright regions** that survive subtraction correspond mainly to the thoracic cage (ribs and spine), the mediastinum, and the bilateral mid-zone opacities that were brighter in the before-treatment radiograph. These opacities stand out against the dark lung fields and illustrate where the first image was more attenuating than the second.
- The subtraction is **directional**: only decreases in intensity from Image 1 to Image 2 are represented. Any increase from Image 1 to Image 2 is clipped to black and cannot be distinguished from "no difference". Differences caused by slightly different positioning, exposure and side markers also remain visible — for example, residual "R" and "L" markers appear in the subtraction even though they are not anatomical structures.
- Colour subtraction is visually and numerically identical because B = G = R.

### 4.4 Image Blending (Step 5)

![Blend weight comparison](outputs/blend_weight_comparison.png)

*Figure 2. Weighted blending for grayscale (top row) and colour/BGR (bottom row) images with weights 0.7/0.3, 0.5/0.5 and 0.3/0.7. Weight `w1` applies to Image 1 (before treatment); weight `w2` applies to Image 2 (after treatment).*

| Weights (w1 / w2) | Grayscale mean | Colour mean | Mean vs Image 1 | Mean vs Image 2 | Dominant visual contribution |
|---|---|---|---|---|---|
| 0.5 / 0.5 | 152.02 | 152.02 | −14.52 | +14.53 | Balanced combination of both stages |
| 0.7 / 0.3 | 157.83 | 157.83 | −8.71 | +20.34 | Closer to Image 1: brighter overall, with more of the diffuse before-treatment haziness retained |
| 0.3 / 0.7 | 146.20 | 146.20 | −20.34 | +8.71 | Closer to Image 2: darker, clearer lung fields and a more distinct diaphragm/abdomen appearance |

**Observed changes:**

- Blending **combines** the intensities rather than simply increasing or decreasing them. Its mean always lies between the two original means because the weights are positive and sum to 1.
- At **0.5 / 0.5**, both stages contribute equally. The result looks like a midway composite: the before-treatment opacities are still visible, while the darker, better-aerated lung fields of the after-treatment image show through. The mean (152.02) is approximately the average of the two original means (152.01; the small difference of 0.003 comes from rounding back to `uint8`).
- Increasing Image 1's weight to **0.7** raises the mean to 157.83 and makes the blend look more like the before-treatment image (more diffuse bright opacity, whiter appearance). Increasing Image 2's weight to **0.7** lowers the mean to 146.20 and makes the blend look more like the after-treatment image (darker lungs, clearer contours).
- **No blending pixel reaches 255 and no pixel is zero**, unlike addition and subtraction. Blending preserves the full tonal range and avoids both saturation and clipping.
- Colour blends are identical to grayscale blends for the same reason as above (B = G = R).

---

## 5. Pixel Intensity Comparison (Step 7)

| Image / operation | Weights (w1 / w2) | Grayscale mean | Colour (BGR) mean | Grayscale change vs Image 1 | Grayscale change vs Image 2 |
|---|---|---|---|---|---|
| Original 1 — before treatment | — | 166.54 | 166.54 | 0.00 | +29.06 |
| Original 2 — after treatment | — | 137.49 | 137.49 | −29.06 | 0.00 |
| Addition (Image 1 + Image 2) | 1.0 / 1.0 | **225.58** | 225.58 | +59.04 | +88.09 |
| Subtraction (Image 1 − Image 2) | 1.0 / −1.0 | **33.06** | 33.06 | −133.48 | −104.43 |
| Blending | 0.5 / 0.5 | **152.02** | 152.02 | −14.52 | +14.53 |
| Blending | 0.7 / 0.3 | **157.83** | 157.83 | −8.71 | +20.34 |
| Blending | 0.3 / 0.7 | **146.20** | 146.20 | −20.34 | +8.71 |

*Means are on the 0–255 intensity scale over all 230,400 pixels. Colour values are identical to grayscale values for this monochrome image pair because each colour pixel has B = G = R.*

**Intensity ranking:** Subtraction (33.06) < Original 2 (137.49) < Blend 0.3/0.7 (146.20) < Blend 0.5/0.5 (152.02) < Blend 0.7/0.3 (157.83) < Original 1 (166.54) < Addition (225.58).

### Saturation, zero values and clipping summary (grayscale)

| Result | Pixels at 255 (maximum) | Zero-valued pixels | Negative-clipped pixels (`Img1 < Img2`) | Positive-difference pixels (`Img1 > Img2`) |
|---|---|---|---|---|
| Addition | 150,892 (65.49%) | 0 (0.00%) | not applicable | not applicable |
| Subtraction | 0 (0.00%) | 44,110 (19.14%) | 42,248 (18.34%) | 186,290 (80.86%) |
| Blending 0.5 / 0.5 | 0 (0.00%) | 0 (0.00%) | not applicable | not applicable |
| Blending 0.7 / 0.3 | 0 (0.00%) | 0 (0.00%) | not applicable | not applicable |
| Blending 0.3 / 0.7 | 0 (0.00%) | 0 (0.00%) | not applicable | not applicable |

The colour-format results have exactly the same counts and percentages as the grayscale results. Full-precision values for both domains are recorded in [`outputs/pixel_intensity_analysis.csv`](outputs/pixel_intensity_analysis.csv).

**Which operation increases, decreases or combines intensity?**

- **Addition increases intensity** for both inputs and pushes values towards the 0–255 ceiling; once a channel reaches 255, further increase is lost to saturation.
- **Subtraction decreases intensity** because it retains only positive differences `Img1 − Img2` and discards negative ones; its result is always less than or equal to Image 1.
- **Blending combines intensity** as a weighted average. It never exceeds the brighter input or falls below the darker input, and the weights directly control which stage contributes more.

---

## 6. Final Observation and Result (Step 8)

### 6.1 Observations on visual appearance and effectiveness

| Operation | Pixel-intensity effect (mean) | Visual appearance | Effectiveness for comparing the two stages |
|---|---|---|---|
| **Addition** | 166.54 and 137.49 → **225.58**; 65.49% of pixels saturated at 255 | Washed out and over-bright; most of the lower image and brighter thoracic structures become pure white; lung detail is largely lost | **Least effective** for medical comparison. It demonstrates brightness increase and upper clipping, but the severe loss of contrast hides differences rather than clarifying them. |
| **Subtraction** | 166.54 → **33.06**; 80.86% positive differences kept, 18.34% negative differences clipped to zero | Dark difference map; ribs, spine and bilateral mid-zone opacities from Image 1 stand out as brighter structures, while regions where Image 2 is brighter disappear into black | **Effective as a one-sided difference map** for locating regions that became less intense after treatment. It is limited because increases are clipped and lost, and positioning, exposure and marker differences also appear in the result. |
| **Blending** | Intermediate: **157.83** (0.7/0.3), **152.02** (0.5/0.5), **146.20** (0.3/0.7); no saturation or zero clipping | Both stages are visible in one image; 0.5/0.5 balances them, 0.7/0.3 retains more before-treatment haziness, and 0.3/0.7 retains more after-treatment clarity | **Most effective for visual comparison.** It preserves detail from both images and lets the observer shift emphasis between stages. It is a qualitative overlay, however, not a quantitative measure of change. |

### 6.2 Conclusion

All required arithmetic operations were implemented with OpenCV on both single-channel grayscale images and three-channel colour-format images. **Addition** increased the mean intensity to 225.58 but saturated 65.49% of pixels at the maximum value, producing an over-exposed image unsuitable for detailed comparison. **Subtraction** produced a dark, directional difference map with a mean of 33.06, clearly highlighting the ribs, mediastinum and bilateral opacities that were brighter before treatment, but clipping every pixel where the after-treatment image was brighter (18.34% of the image) and retaining non-anatomical alignment/exposure differences. **Weighted blending** gave intermediate means between 146.20 and 157.83 with no clipping, and changing the weights from 0.7/0.3 to 0.5/0.5 to 0.3/0.7 progressively shifted the visual result from the before-treatment image towards the after-treatment image.

Overall, **weighted blending is the most effective operation for visual comparison** of the two treatment stages, **subtraction is the most useful for highlighting positive intensity reductions**, and **addition is the least effective** because of severe saturation. The colour and grayscale results were identical here only because the source radiographs are monochrome (B = G = R); the same code applies arithmetic channel-by-channel to genuinely coloured medical images. These operations are educational image-processing tools and not a substitute for clinical interpretation.

---

## 7. Files and Reproducibility

| File | Description |
|---|---|
| `medical_image_arithmetic.py` | Complete OpenCV program for Steps 1–7 |
| `input/before_treatment.png`, `input/after_treatment.png` | Input medical images |
| `outputs/step6_result_panel.png` | Single display of the eight required images (Figure 1) |
| `outputs/blend_weight_comparison.png` | Grayscale and colour blending at all three weight pairs (Figure 2) |
| `outputs/pixel_intensity_analysis.csv` | Full-precision intensity, saturation and clipping statistics |
| `outputs/grayscale_*.png`, `outputs/colour_*.png` | Individual addition, subtraction and blending result images |
| `REPORT.md` | This report |

```bash
# Run, save all results and print the analysis
python medical_image_arithmetic.py

# Also open the display panels interactively
python medical_image_arithmetic.py --show
```

Tested environment: Python 3.14.6, OpenCV 5.1.0, NumPy 2.5.5, Matplotlib 3.11.2.
