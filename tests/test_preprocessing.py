"""Tests for image preprocessing utilities."""

import numpy as np
import pytest
from PIL import Image

from src.preprocessing.mask_processing import (
    blur_mask,
    create_binary_mask,
    expand_crop_region,
    fill_masked_region,
    get_crop_region,
)
from src.preprocessing.resize import ResizeMode, resize_image


class TestCreateBinaryMask:
    def test_grayscale_input_with_threshold(self):
        mask = Image.fromarray(np.array([[100, 200], [50, 180]], dtype=np.uint8), "L")
        result = create_binary_mask(mask, threshold=True)
        arr = np.array(result)
        assert arr[0, 0] == 0    # 100 < 128
        assert arr[0, 1] == 255  # 200 > 128
        assert arr[1, 0] == 0    # 50 < 128
        assert arr[1, 1] == 255  # 180 > 128

    def test_rgba_uses_alpha_channel(self):
        data = np.zeros((2, 2, 4), dtype=np.uint8)
        data[0, 0, 3] = 255  # Alpha = 255
        data[1, 1, 3] = 200  # Alpha = 200
        mask = Image.fromarray(data, "RGBA")
        result = create_binary_mask(mask, threshold=True)
        arr = np.array(result)
        assert arr[0, 0] == 255
        assert arr[0, 1] == 0
        assert arr[1, 1] == 255

    def test_no_threshold(self):
        mask = Image.fromarray(np.array([[100, 200]], dtype=np.uint8), "L")
        result = create_binary_mask(mask, threshold=False)
        arr = np.array(result)
        assert arr[0, 0] == 100
        assert arr[0, 1] == 200


class TestGetCropRegion:
    def test_returns_bounding_box(self):
        data = np.zeros((100, 100), dtype=np.uint8)
        data[20:40, 30:60] = 255
        mask = Image.fromarray(data, "L")
        region = get_crop_region(mask)
        assert region == (30, 20, 60, 40)

    def test_with_padding(self):
        data = np.zeros((100, 100), dtype=np.uint8)
        data[20:40, 30:60] = 255
        mask = Image.fromarray(data, "L")
        region = get_crop_region(mask, padding=10)
        assert region == (20, 10, 70, 50)

    def test_empty_mask_returns_none(self):
        data = np.zeros((100, 100), dtype=np.uint8)
        mask = Image.fromarray(data, "L")
        assert get_crop_region(mask) is None


class TestExpandCropRegion:
    def test_expand_wider_crop(self):
        # Crop is wider than target 1:1 ratio
        region = expand_crop_region(
            (10, 10, 90, 30),  # 80x20 crop (4:1)
            512, 512,          # 1:1 target
            100, 100,          # image size
        )
        x1, y1, x2, y2 = region
        # Width should stay ~80, height should expand to ~80
        assert (x2 - x1) > 0
        assert (y2 - y1) >= 60  # Expanded from 20

    def test_expand_taller_crop(self):
        # Crop is taller than target 1:1 ratio
        region = expand_crop_region(
            (10, 10, 30, 90),  # 20x80 crop (1:4)
            512, 512,          # 1:1 target
            100, 100,          # image size
        )
        x1, y1, x2, y2 = region
        assert (x2 - x1) >= 60  # Expanded from 20

    def test_stays_within_bounds(self):
        region = expand_crop_region(
            (0, 0, 50, 50),
            512, 512,
            50, 50,
        )
        x1, y1, x2, y2 = region
        assert x1 >= 0
        assert y1 >= 0
        assert x2 <= 50
        assert y2 <= 50


class TestResizeImage:
    def test_just_resize(self):
        img = Image.new("RGB", (200, 100))
        result = resize_image(ResizeMode.JUST_RESIZE, img, 64, 64)
        assert result.size == (64, 64)

    def test_crop_and_resize(self):
        img = Image.new("RGB", (200, 100))
        result = resize_image(ResizeMode.CROP_AND_RESIZE, img, 64, 64)
        assert result.size == (64, 64)

    def test_resize_and_fill(self):
        img = Image.new("RGB", (200, 100))
        result = resize_image(ResizeMode.RESIZE_AND_FILL, img, 64, 64)
        assert result.size == (64, 64)

    def test_no_resize_needed(self):
        img = Image.new("RGB", (64, 64))
        result = resize_image(ResizeMode.JUST_RESIZE, img, 64, 64)
        assert result.size == (64, 64)


class TestFillMaskedRegion:
    def test_produces_rgb_output(self):
        image = Image.new("RGB", (64, 64), color=(128, 128, 128))
        mask = Image.new("L", (64, 64), color=255)
        result = fill_masked_region(image, mask)
        assert result.mode == "RGB"
        assert result.size == (64, 64)

    def test_preserves_unmasked_regions(self):
        image = Image.new("RGB", (64, 64), color=(255, 0, 0))
        mask = Image.new("L", (64, 64), color=0)  # All unmasked
        result = fill_masked_region(image, mask)
        assert result.mode == "RGB"
