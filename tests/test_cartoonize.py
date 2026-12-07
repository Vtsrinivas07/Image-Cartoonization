"""Tests for the OpenCV Image Cartoonization pipeline."""
import numpy as np
import cv2
import pytest

from cartoonize import (
    cartoonize_image,
    color_quantization,
    compute_ssim,
    edge_mask,
    enhance_saturation,
    read_file,
    sharpen_image,
)


def _make_sample_image(width: int = 128, height: int = 128) -> np.ndarray:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[: height // 2, : width // 2] = [220, 60, 40]
    img[: height // 2, width // 2 :] = [40, 180, 90]
    img[height // 2 :, : width // 2] = [50, 100, 230]
    img[height // 2 :, width // 2 :] = [235, 210, 70]
    cv2.circle(img, (width // 2, height // 2), 28, (255, 255, 255), -1)
    return img


def test_read_file_missing_raises():
    with pytest.raises(FileNotFoundError):
        read_file("non_existent_image_file_12345.png")


def test_edge_mask_shape_and_binary_values():
    img = _make_sample_image()
    mask = edge_mask(img, line_size=7, blur_value=7)
    assert mask.shape == img.shape[:2]
    assert set(np.unique(mask)).issubset({0, 255})


def test_edge_mask_invalid_params():
    img = _make_sample_image()
    with pytest.raises(ValueError):
        edge_mask(img, line_size=6, blur_value=7)
    with pytest.raises(ValueError):
        edge_mask(img, line_size=7, blur_value=2)


def test_color_quantization_reduces_unique_colors():
    rng = np.random.default_rng(42)
    img = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    quantized = color_quantization(img, k=5)
    assert quantized.shape == img.shape
    assert quantized.dtype == np.uint8
    unique_colors = np.unique(quantized.reshape(-1, 3), axis=0)
    assert len(unique_colors) <= 5


def test_sharpen_and_saturation_preserve_shape_and_dtype():
    img = _make_sample_image()
    sharp = sharpen_image(img, kernel_intensity=1.0)
    sat = enhance_saturation(sharp, saturation_factor=1.3)
    assert sharp.shape == img.shape and sharp.dtype == np.uint8
    assert sat.shape == img.shape and sat.dtype == np.uint8


def test_end_to_end_cartoonize_image(tmp_path):
    in_path = tmp_path / "sample.png"
    out_path = tmp_path / "cartoon.png"
    grid_path = tmp_path / "grid.png"

    sample_rgb = _make_sample_image()
    cv2.imwrite(str(in_path), cv2.cvtColor(sample_rgb, cv2.COLOR_RGB2BGR))

    result = cartoonize_image(
        str(in_path),
        output_path=str(out_path),
        total_color=6,
        save_grid_path=str(grid_path),
    )

    assert out_path.exists()
    assert grid_path.exists()
    assert result.shape == sample_rgb.shape
    score = compute_ssim(sample_rgb, result)
    assert 0.0 <= score <= 1.0
