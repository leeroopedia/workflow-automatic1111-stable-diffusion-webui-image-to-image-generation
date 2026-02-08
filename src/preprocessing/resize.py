"""
Image resizing strategies for the img2img pipeline.

Implements the resize modes from AUTOMATIC1111's WebUI: just resize,
crop and resize, and resize and fill.
"""

import logging
from enum import IntEnum

from PIL import Image, ImageFilter

logger = logging.getLogger(__name__)


class ResizeMode(IntEnum):
    """Available image resize strategies."""

    JUST_RESIZE = 0       # Stretch/squash to exact dimensions
    CROP_AND_RESIZE = 1   # Preserve aspect ratio by center-cropping
    RESIZE_AND_FILL = 2   # Preserve aspect ratio by padding with blurred content


def resize_image(
    mode: int, image: Image.Image, width: int, height: int
) -> Image.Image:
    """Resize an image using the specified strategy.

    Args:
        mode: Resize strategy (see ResizeMode enum).
        image: Input PIL Image.
        width: Target width.
        height: Target height.

    Returns:
        Resized PIL Image at the target dimensions.
    """
    if image.width == width and image.height == height:
        return image.copy()

    mode = ResizeMode(mode)
    logger.debug(
        "Resizing %dx%d -> %dx%d (mode=%s)",
        image.width, image.height, width, height, mode.name,
    )

    if mode == ResizeMode.JUST_RESIZE:
        return image.resize((width, height), Image.LANCZOS)

    elif mode == ResizeMode.CROP_AND_RESIZE:
        return _crop_and_resize(image, width, height)

    elif mode == ResizeMode.RESIZE_AND_FILL:
        return _resize_and_fill(image, width, height)

    else:
        raise ValueError(f"Unknown resize mode: {mode}")


def _crop_and_resize(
    image: Image.Image, width: int, height: int
) -> Image.Image:
    """Resize preserving aspect ratio, then center-crop to target size."""
    ratio = width / height
    src_ratio = image.width / image.height

    if src_ratio > ratio:
        # Source is wider: fit height, crop width
        new_height = height
        new_width = int(height * src_ratio)
    else:
        # Source is taller: fit width, crop height
        new_width = width
        new_height = int(width / src_ratio)

    resized = image.resize((new_width, new_height), Image.LANCZOS)

    # Center crop
    left = (new_width - width) // 2
    top = (new_height - height) // 2
    return resized.crop((left, top, left + width, top + height))


def _resize_and_fill(
    image: Image.Image, width: int, height: int
) -> Image.Image:
    """Resize preserving aspect ratio, then fill borders with blurred content."""
    ratio = width / height
    src_ratio = image.width / image.height

    if src_ratio > ratio:
        # Source is wider: fit width, pad top/bottom
        new_width = width
        new_height = int(width / src_ratio)
    else:
        # Source is taller: fit height, pad left/right
        new_height = height
        new_width = int(height * src_ratio)

    resized = image.resize((new_width, new_height), Image.LANCZOS)

    # Create blurred background at full target size
    background = image.resize((width, height), Image.LANCZOS)
    background = background.filter(ImageFilter.GaussianBlur(radius=16))

    # Paste resized image centered on the blurred background
    x_offset = (width - new_width) // 2
    y_offset = (height - new_height) // 2
    background.paste(resized, (x_offset, y_offset))

    return background
