# Image Cartoonization

A computer vision pipeline built with **OpenCV** and **Python** that transforms real-world photographs into stylized cartoon illustrations using edge detection, K-means color quantization, bilateral filtering, edge sharpening, and HSV saturation enhancement.

---

## Pipeline Stages

1. **Image Reading & Preprocessing:** Loads the input image and converts BGR (OpenCV default) to RGB.
2. **Edge Detection & Enhancement (`edge_mask`):** Converts to grayscale, applies median blur to suppress noise while preserving sharp boundaries, runs adaptive thresholding (`ADAPTIVE_THRESH_MEAN_C`), and refines contours with morphological closing.
3. **Color Quantization (`color_quantization`):** Uses K-means clustering (`k=9` by default) to collapse smooth gradients into flat, uniform cartoon color regions.
4. **Bilateral Filtering:** Applies edge-preserving smoothing (`d=7`, `sigmaColor=200`, `sigmaSpace=200`) to flatten textures without blurring edges.
5. **Edge Integration & Sharpening (`sharpen_image`):** Combines quantized/smoothed regions with the binary edge mask via `cv2.bitwise_and`, then applies a 3x3 sharpening kernel.
6. **Saturation Enhancement (`enhance_saturation`):** Optionally boosts HSV saturation (`1.3x`) for vivid comic-style colors and evaluates Structural Similarity Index (`SSIM`).

---

## Empirical Parameter Settings

| Parameter | Tested Range | Selected Default | Rationale |
| :--- | :---: | :---: | :--- |
| `line_size` (`blockSize`) | 3 – 11 | `7` | Balances edge detail against noise sensitivity |
| `blur_value` | 3 – 11 | `7` | Suppresses speckle noise without eroding facial/object edges |
| `total_color` (`k`) | 5 – 15 | `9` | Flat cartoon color zones without excessive posterization |
| Bilateral `d` | 5 – 9 | `7` | Speed vs. smoothing trade-off |
| `sigmaColor` / `sigmaSpace` | — | `200` / `200` | Pronounced uniform color regions |
| `saturation_factor` | — | `1.3` | Vibrant cartoon palette |

---

## Project Structure

```text
Image-Cartoonization/
├── cartoonize.py                  # Core 6-stage pipeline + CLI
├── Image_Cartoonization.ipynb     # Google Colab & Jupyter Notebook
├── tests/
│   └── test_cartoonize.py         # Pytest unit and integration tests
├── docs/
│   └── Project_Report.pdf         # Full academic project report (SRM University-AP)
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run via CLI

```bash
python cartoonize.py path/to/input.jpg -o output_cartoon.png --save-grid steps_grid.png
```

Options:
* `--line-size 7` — odd neighborhood size for adaptive edge thresholding
* `--blur-value 7` — odd kernel size for median blur
* `-k 9` — number of K-means color clusters
* `--no-saturation` — skip the HSV saturation boost
* `--show-steps` / `--save-grid` — visualize or export all intermediate stages

### 3. Run in Google Colab / Jupyter

Open `Image_Cartoonization.ipynb` in Google Colab or Jupyter Notebook and run the cells interactively.

### 4. Run Tests

```bash
pytest -v
```

---

## Team & Credits

Developed at **SRM University–AP** (Department of Computer Science and Engineering, April 2025) under the guidance of **Dr. Kanaparthi Suresh Kumar**:

* **Tirumala Srinivas Vuriti** (`AP22110010992`)
* **Hema Swaroop Andra** (`AP22110011030`)
* **Aniketh Dilip** (`AP22110011031`)
* **Umesh Chandra Kotta** (`AP22110010681`)

---

## License

Licensed under the [MIT License](LICENSE).
