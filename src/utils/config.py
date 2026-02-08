"""
Configuration loading and merging.

Loads YAML configuration files and provides typed access to parameters,
with support for CLI override merging.
"""

import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict[str, Any]:
    """Load a YAML configuration file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Parsed configuration as a nested dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    logger.info("Loading config: %s", config_path)
    with open(path, "r") as f:
        config = yaml.safe_load(f)

    return config or {}


def merge_config_with_args(config: dict, args: dict) -> dict:
    """Merge CLI arguments into a configuration dictionary.

    CLI arguments take precedence over config file values. Only non-None
    CLI values override the config.

    Args:
        config: Base configuration from YAML file.
        args: CLI argument dictionary (from argparse).

    Returns:
        Merged configuration dictionary.
    """
    merged = _deep_copy_dict(config)

    # Map flat CLI args to nested config structure
    arg_mapping = {
        "prompt": ("generation", "prompt"),
        "negative_prompt": ("generation", "negative_prompt"),
        "width": ("generation", "width"),
        "height": ("generation", "height"),
        "steps": ("generation", "num_inference_steps"),
        "cfg_scale": ("generation", "cfg_scale"),
        "denoising_strength": ("generation", "denoising_strength"),
        "seed": ("generation", "seed"),
        "batch_size": ("generation", "batch_size"),
        "sampler": ("generation", "sampler"),
        "image": ("input", "image_path"),
        "mask": ("input", "mask_path"),
        "mode": ("input", "mode"),
        "resize_mode": ("input", "resize_mode"),
        "mask_blur": ("inpainting", "mask_blur"),
        "inpainting_fill": ("inpainting", "inpainting_fill"),
        "inpaint_full_res": ("inpainting", "inpaint_full_res"),
        "inpaint_full_res_padding": ("inpainting", "inpaint_full_res_padding"),
        "mask_invert": ("inpainting", "mask_invert"),
        "input_dir": ("batch", "input_dir"),
        "output_dir": ("batch", "output_dir"),
        "mask_dir": ("batch", "mask_dir"),
        "output_format": ("output", "format"),
    }

    for arg_name, config_path in arg_mapping.items():
        value = args.get(arg_name)
        if value is not None:
            section, key = config_path
            if section not in merged:
                merged[section] = {}
            merged[section][key] = value

    return merged


def _deep_copy_dict(d: dict) -> dict:
    """Create a deep copy of a nested dictionary."""
    result = {}
    for k, v in d.items():
        if isinstance(v, dict):
            result[k] = _deep_copy_dict(v)
        elif isinstance(v, list):
            result[k] = list(v)
        else:
            result[k] = v
    return result
