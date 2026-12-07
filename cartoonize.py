"""Image Cartoonization pipeline using OpenCV and K-means color quantization."""
from __future__ import annotations

import argparse
import os
import time
from typing import Dict, Optional

import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import structural_similarity as ssim


def read_file(filename: str) -> np.ndarray:
    """Read an image from disk and convert from BGR to RGB."""
    img = cv2.imread(filename)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {filename}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def edge_mask(img: np.ndarray, line_size: int = 7, blur_value: int = 7) -> np.ndarray:
    """Create a cartoon-style edge mask using median blur and adaptive thresholding."""
    if line_size < 3 or line_size % 2 == 0:
        raise ValueError("line_size must be an odd integer >= 3")
    if blur_value < 3 or blur_value % 2 == 0:
        raise ValueError("blur_value must be an odd integer >= 3")

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    gray_blur = cv2.medianBlur(gray, blur_value)
    edges = cv2.adaptiveThreshold(
        gray_blur,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        blockSize=line_size,
        C=blur_value,
    )
    kernel = np.ones((1, 1), np.uint8)
    return cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)


def color_quantization(img: np.ndarray, k: int = 9) -> np.ndarray:
    """Reduce the image color palette to k representative colors using K-means clustering."""
    if k < 1:
        raise ValueError("k must be at least 1")

    data = np.float32(img).reshape((-1, 3))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.001)
    _, label, center = cv2.kmeans(
        data, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS
    )
    center = np.uint8(center)
    result = center[label.flatten()]
    return result.reshape(img.shape)


def sharpen_image(img: np.ndarray, kernel_intensity: float = 1.0) -> np.ndarray:
    """Sharpen image edges and details with a 3x3 convolution kernel."""
    center_value = 5.0 * kernel_intensity
    kernel = np.array(
        [[0.0, -1.0, 0.0], [-1.0, center_value, -1.0], [0.0, -1.0, 0.0]],
        dtype=np.float32,
    )
    sharp = cv2.filter2D(img, -1, kernel)
    return np.clip(sharp, 0, 255).astype(np.uint8)


def enhance_saturation(img: np.ndarray, saturation_factor: float = 1.3) -> np.ndarray:
    """Scale HSV saturation channel to make cartoon colors more vibrant."""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * saturation_factor, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


def compute_ssim(original: np.ndarray, cartoon: np.ndarray) -> float:
    """Compute structural similarity index (SSIM) between original and cartoonized RGB images."""
    return float(ssim(original, cartoon, channel_axis=2))


def plot_pipeline_steps(results: Dict[str, np.ndarray], save_grid_path: Optional[str] = None) -> None:
    """Display intermediate cartoonization stages in a matplotlib grid."""
    num_steps = len(results)
    num_cols = 3
    num_rows = (num_steps + num_cols - 1) // num_cols

    plt.figure(figsize=(18, 6 * num_rows))
    for i, (step_name, step_img) in enumerate(results.items()):
        plt.subplot(num_rows, num_cols, i + 1)
        plt.title(step_name)
        plt.imshow(step_img)
        plt.axis("off")

    plt.tight_layout()
    if save_grid_path:
        plt.savefig(save_grid_path, bbox_inches="tight")
    else:
        plt.show()
    plt.close()


def cartoonize_image(
    img_path: str,
    output_path: str = "cartoonized_enhanced.png",
    line_size: int = 7,
    blur_value: int = 7,
    total_color: int = 9,
    d_value: int = 7,
    sigma_color: float = 200.0,
    sigma_space: float = 200.0,
    kernel_intensity: float = 1.0,
    saturation_boost: bool = True,
    saturation_factor: float = 1.3,
    show_steps: bool = False,
    save_grid_path: Optional[str] = None,
) -> np.ndarray:
    """Run the full 6-stage image cartoonization pipeline and save the output image."""
    start_time = time.time()

    img = read_file(img_path)
    original = img.copy()
    results: Dict[str, np.ndarray] = {"Original": original}

    # Stage 1 & 2: Edge detection mask
    edges = edge_mask(img, line_size=line_size, blur_value=blur_value)
    results["Edge Mask"] = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)

    # Stage 3: Color quantization via K-means
    img_quantized = color_quantization(img, k=total_color)
    results["Color Quantized"] = img_quantized

    # Stage 4: Bilateral filtering (edge-preserving smoothing)
    blurred = cv2.bilateralFilter(
        img_quantized, d=d_value, sigmaColor=sigma_color, sigmaSpace=sigma_space
    )
    results["Bilateral Filtered"] = blurred

    # Stage 5: Combine edges with filtered image and sharpen
    cartoon = cv2.bitwise_and(blurred, blurred, mask=edges)
    results["Basic Cartoon"] = cartoon

    cartoon_sharp = sharpen_image(cartoon, kernel_intensity=kernel_intensity)
    results["Sharpened"] = cartoon_sharp

    # Stage 6: Optional HSV saturation enhancement
    if saturation_boost:
        cartoon_sharp = enhance_saturation(
            cartoon_sharp, saturation_factor=saturation_factor
        )
        results["Final (Saturation Enhanced)"] = cartoon_sharp

    if show_steps or save_grid_path:
        plot_pipeline_steps(results, save_grid_path=save_grid_path)

    out_dir = os.path.dirname(os.path.abspath(output_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    cartoon_bgr = cv2.cvtColor(cartoon_sharp, cv2.COLOR_RGB2BGR)
    cv2.imwrite(output_path, cartoon_bgr)

    elapsed = time.time() - start_time
    similarity = compute_ssim(original, cartoon_sharp)
    print(f"Enhanced cartoonized image saved as {output_path}")
    print(f"Processing time: {elapsed:.2f}s | SSIM: {similarity:.4f}")
    return cartoon_sharp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Transform an image into a stylized cartoon using OpenCV and K-means clustering."
    )
    parser.add_argument("input", help="Path to input image")
    parser.add_argument(
        "-o", "--output", default="cartoonized_enhanced.png", help="Path to save output image"
    )
    parser.add_argument("--line-size", type=int, default=7, help="Odd blockSize for edge mask (default: 7)")
    parser.add_argument("--blur-value", type=int, default=7, help="Odd median blur kernel size (default: 7)")
    parser.add_argument("-k", "--colors", type=int, default=9, help="K-means color clusters (default: 9)")
    parser.add_argument("--no-saturation", action="store_true", help="Disable HSV saturation boost")
    parser.add_argument("--show-steps", action="store_true", help="Plot intermediate pipeline stages")
    parser.add_argument("--save-grid", default=None, help="Optional path to save pipeline steps grid")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cartoonize_image(
        img_path=args.input,
        output_path=args.output,
        line_size=args.line_size,
        blur_value=args.blur_value,
        total_color=args.colors,
        saturation_boost=not args.no_saturation,
        show_steps=args.show_steps,
        save_grid_path=args.save_grid,
    )
