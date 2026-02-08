"""
Mask processing utilities for inpainting workflows.

Implements mask binarization, blurring, crop region detection, and
masked region filling — mirroring AUTOMATIC1111's masking.py and
processing.py mask handling logic.
"""

import logging
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageFilter, ImageOps

logger = logging.getLogger(__name__)


def create_binary_mask(
    mask: Image.Image, threshold: bool = True
) -> Image.Image:
    """Convert a mask image to a binary (black/white) L-mode image.

    If the input has an alpha channel (RGBA), the alpha channel is used
    as the mask. Otherwise, the image is converted to grayscale.

    Args:
        mask: Input mask image in any mode.
        threshold: If True, apply hard threshold at 128 to produce
            pure black (0) and white (255) values.

    Returns:
        Grayscale (L-mode) PIL Image with mask values.
    """
    if mask.mode == "RGBA":
        # Use alpha channel as the mask source
        _, _, _, alpha = mask.split()
        result = alpha
    else:
        result = mask.convert("L")

    if threshold:
        result = result.point(lambda x: 255 if x > 128 else 0)

    return result


def blur_mask(
    mask: Image.Image, blur_x: int = 4, blur_y: int = 4
) -> Image.Image:
    """Apply separate horizontal and vertical Gaussian blur to a mask.

    Uses OpenCV for directional Gaussian blur, matching the AUTOMATIC1111
    implementation that blurs X and Y axes independently.

    Args:
        mask: Grayscale (L-mode) mask image.
        blur_x: Horizontal blur radius in pixels.
        blur_y: Vertical blur radius in pixels.

    Returns:
        Blurred mask image.
    """
    np_mask = np.array(mask)

    if blur_x > 0:
        kernel_size = 2 * int(2.5 * blur_x + 0.5) + 1
        np_mask = cv2.GaussianBlur(np_mask, (kernel_size, 1), blur_x)

    if blur_y > 0:
        kernel_size = 2 * int(2.5 * blur_y + 0.5) + 1
        np_mask = cv2.GaussianBlur(np_mask, (1, kernel_size), blur_y)

    return Image.fromarray(np_mask)


def get_crop_region(
    mask: Image.Image, padding: int = 0
) -> Optional[tuple[int, int, int, int]]:
    """Find the bounding box of non-zero regions in a mask.

    Args:
        mask: Grayscale (L-mode) mask image.
        padding: Extra pixels to add around the bounding box on all sides.

    Returns:
        Tuple of (x1, y1, x2, y2) for the crop region, or None if the
        mask is entirely black.
    """
    if not isinstance(mask, Image.Image):
        mask = Image.fromarray(mask)

    box = mask.getbbox()
    if box is None:
        return None

    x1, y1, x2, y2 = box
    if padding > 0:
        x1 = max(x1 - padding, 0)
        y1 = max(y1 - padding, 0)
        x2 = min(x2 + padding, mask.size[0])
        y2 = min(y2 + padding, mask.size[1])

    return (x1, y1, x2, y2)


def expand_crop_region(
    crop_region: tuple[int, int, int, int],
    processing_width: int,
    processing_height: int,
    image_width: int,
    image_height: int,
) -> tuple[int, int, int, int]:
    """Expand a crop region to match the aspect ratio of processing dimensions.

    Ensures the cropped area has the same aspect ratio as the target processing
    size, expanding symmetrically while staying within image boundaries.

    Args:
        crop_region: Original (x1, y1, x2, y2) bounding box.
        processing_width: Target processing width.
        processing_height: Target processing height.
        image_width: Width of the full source image.
        image_height: Height of the full source image.

    Returns:
        Expanded (x1, y1, x2, y2) with matching aspect ratio.
    """
    x1, y1, x2, y2 = crop_region

    ratio_crop = (x2 - x1) / max(y2 - y1, 1)
    ratio_target = processing_width / max(processing_height, 1)

    if ratio_crop > ratio_target:
        # Crop is wider than target: expand height
        desired_height = (x2 - x1) / ratio_target
        diff = int(desired_height - (y2 - y1))
        y1 -= diff // 2
        y2 += diff - diff // 2

        if y2 >= image_height:
            y1 -= y2 - image_height
            y2 = image_height
        if y1 < 0:
            y2 = min(y2 - y1, image_height)
            y1 = 0
    else:
        # Crop is taller than target: expand width
        desired_width = (y2 - y1) * ratio_target
        diff = int(desired_width - (x2 - x1))
        x1 -= diff // 2
        x2 += diff - diff // 2

        if x2 >= image_width:
            x1 -= x2 - image_width
            x2 = image_width
        if x1 < 0:
            x2 = min(x2 - x1, image_width)
            x1 = 0

    return (x1, y1, x2, y2)


def fill_masked_region(image: Image.Image, mask: Image.Image) -> Image.Image:
    """Fill masked regions with blurred content from surrounding pixels.

    Uses a multi-scale Gaussian blur strategy to create smooth fills that
    blend with the surrounding context, matching the AUTOMATIC1111 fill
    algorithm.

    Args:
        image: RGB input image.
        mask: Grayscale (L-mode) binary mask. White (255) = regions to fill.

    Returns:
        RGB image with masked regions filled.
    """
    image_mod = Image.new("RGBA", (image.width, image.height))

    # Create image with only unmasked pixels visible
    image_masked = Image.new("RGBa", (image.width, image.height))
    image_masked.paste(
        image.convert("RGBA").convert("RGBa"),
        mask=ImageOps.invert(mask.convert("L")),
    )
    image_masked = image_masked.convert("RGBa")

    # Multi-scale blur fill: large radii first for smooth gradients,
    # smaller radii for detail preservation
    for radius, repeats in [(256, 1), (64, 1), (16, 2), (4, 4), (2, 2), (0, 1)]:
        blurred = image_masked.filter(ImageFilter.GaussianBlur(radius))
        blurred = blurred.convert("RGBA")
        for _ in range(repeats):
            image_mod.alpha_composite(blurred)

    return image_mod.convert("RGB")
