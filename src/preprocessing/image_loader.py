"""
Image loading utilities for the img2img pipeline.

Handles loading images from file paths, applying EXIF orientation,
and preparing image/mask pairs for processing.
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageOps

logger = logging.getLogger(__name__)

SUPPORTED_FORMATS = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"}


def load_image(path: str, convert_rgb: bool = True) -> Image.Image:
    """Load an image from disk with EXIF orientation correction.

    Args:
        path: Path to the image file.
        convert_rgb: Whether to convert to RGB mode. Defaults to True.

    Returns:
        PIL Image in RGB mode (or original mode if convert_rgb is False).

    Raises:
        FileNotFoundError: If the image file does not exist.
        ValueError: If the file format is not supported.
    """
    filepath = Path(path)
    if not filepath.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    suffix = filepath.suffix.lower()
    if suffix not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported format '{suffix}'. Supported: {SUPPORTED_FORMATS}"
        )

    logger.info("Loading image: %s", path)
    image = Image.open(path)
    image = ImageOps.exif_transpose(image)

    if convert_rgb and image.mode != "RGB":
        logger.debug("Converting image from %s to RGB", image.mode)
        image = image.convert("RGB")

    return image


def load_image_pair(
    image_path: str, mask_path: Optional[str] = None
) -> tuple[Image.Image, Optional[Image.Image]]:
    """Load an image and its optional mask.

    Args:
        image_path: Path to the input image.
        mask_path: Optional path to the mask image. White regions in the mask
            indicate areas to regenerate.

    Returns:
        Tuple of (image, mask) where mask is None if no mask_path provided.
    """
    image = load_image(image_path, convert_rgb=True)

    mask = None
    if mask_path is not None:
        logger.info("Loading mask: %s", mask_path)
        mask = load_image(mask_path, convert_rgb=False)
        if mask.mode != "L":
            mask = mask.convert("L")

    return image, mask


def list_images_in_directory(directory: str) -> list[Path]:
    """List all supported image files in a directory, sorted by name.

    Args:
        directory: Path to the directory to scan.

    Returns:
        Sorted list of Path objects for each supported image file.

    Raises:
        FileNotFoundError: If the directory does not exist.
    """
    dir_path = Path(directory)
    if not dir_path.is_dir():
        raise FileNotFoundError(f"Directory not found: {directory}")

    image_files = [
        f for f in dir_path.iterdir()
        if f.is_file() and f.suffix.lower() in SUPPORTED_FORMATS
    ]
    image_files.sort(key=lambda p: p.name)

    logger.info("Found %d images in %s", len(image_files), directory)
    return image_files


def find_matching_mask(
    image_path: Path, mask_dir: str
) -> Optional[Path]:
    """Find a mask file matching an image filename in the mask directory.

    Looks for a mask with the same stem (filename without extension) in any
    supported format.

    Args:
        image_path: Path to the source image.
        mask_dir: Directory to search for matching masks.

    Returns:
        Path to the matching mask file, or None if not found.
    """
    mask_dir_path = Path(mask_dir)
    stem = image_path.stem

    for ext in SUPPORTED_FORMATS:
        candidate = mask_dir_path / f"{stem}{ext}"
        if candidate.exists():
            logger.debug("Found matching mask: %s", candidate)
            return candidate

    return None
