"""
Output image saving with embedded generation metadata.

Supports PNG (with text chunks), JPEG, and WebP formats.
Generation parameters are embedded in the image metadata for
reproducibility, following the AUTOMATIC1111 infotext convention.
"""

import json
import logging
from pathlib import Path
from typing import Optional

from PIL import Image
from PIL.PngImagePlugin import PngInfo

logger = logging.getLogger(__name__)


def embed_metadata(parameters: dict) -> str:
    """Format generation parameters into a metadata string.

    Produces a string compatible with the AUTOMATIC1111 generation
    parameters format for embedding in image files.

    Args:
        parameters: Dictionary of generation parameters.

    Returns:
        Formatted parameter string.
    """
    parts = []
    key_order = [
        "prompt", "negative_prompt", "steps", "cfg_scale",
        "denoising_strength", "seed", "width", "height",
        "resize_mode", "sampler",
    ]
    for key in key_order:
        if key in parameters and parameters[key] is not None:
            label = key.replace("_", " ").title()
            parts.append(f"{label}: {parameters[key]}")

    # Add any remaining keys not in the ordered list
    for key, value in parameters.items():
        if key not in key_order and value is not None:
            label = key.replace("_", " ").title()
            parts.append(f"{label}: {value}")

    return ", ".join(parts)


def save_image(
    image: Image.Image,
    output_dir: str,
    filename: str,
    parameters: Optional[dict] = None,
    format: str = "png",
    quality: int = 95,
    save_metadata: bool = True,
) -> Path:
    """Save an image to disk with optional generation metadata.

    Args:
        image: PIL Image to save.
        output_dir: Directory to save the image in.
        filename: Filename without extension.
        parameters: Generation parameters to embed as metadata.
        format: Output format — "png", "jpg", or "webp".
        quality: JPEG/WebP compression quality (1-100).
        save_metadata: Whether to embed generation parameters.

    Returns:
        Path to the saved image file.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    ext = format.lower()
    if ext == "jpg":
        ext = "jpeg"

    filepath = output_path / f"{filename}.{format.lower()}"

    save_kwargs: dict = {}

    if ext == "png" and save_metadata and parameters:
        pnginfo = PngInfo()
        info_text = embed_metadata(parameters)
        pnginfo.add_text("parameters", info_text)
        pnginfo.add_text("parameters_json", json.dumps(parameters))
        save_kwargs["pnginfo"] = pnginfo
    elif ext in ("jpeg", "webp"):
        save_kwargs["quality"] = quality

    image.save(str(filepath), **save_kwargs)
    logger.info("Saved: %s", filepath)

    return filepath
