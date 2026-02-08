"""
Model loading utilities for Stable Diffusion img2img and inpainting.

Handles loading diffusion pipelines from Hugging Face model IDs or
local checkpoint files, with configurable precision and device placement.
"""

import logging
from typing import Optional, Union

import torch
from diffusers import (
    AutoPipelineForImage2Image,
    AutoPipelineForInpainting,
    StableDiffusionImg2ImgPipeline,
    StableDiffusionInpaintPipeline,
)

logger = logging.getLogger(__name__)

DTYPE_MAP = {
    "float16": torch.float16,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}


def load_pipeline(
    model_id: str = "stable-diffusion-v1-5/stable-diffusion-v1-5",
    checkpoint_path: Optional[str] = None,
    vae_path: Optional[str] = None,
    dtype: str = "float16",
    device: str = "cuda",
    enable_inpainting: bool = False,
) -> Union[StableDiffusionImg2ImgPipeline, StableDiffusionInpaintPipeline]:
    """Load a Stable Diffusion pipeline for img2img or inpainting.

    Args:
        model_id: Hugging Face model identifier. Used if checkpoint_path is None.
        checkpoint_path: Path to a local .safetensors or .ckpt file.
            Overrides model_id if provided.
        vae_path: Optional path to a separate VAE model file.
        dtype: Tensor precision — "float16", "float32", or "bfloat16".
        device: Target device — "cuda", "cpu", or "mps".
        enable_inpainting: If True, load an inpainting-specific pipeline.

    Returns:
        A configured diffusers pipeline ready for inference.

    Raises:
        ValueError: If the dtype string is unrecognized.
    """
    if dtype not in DTYPE_MAP:
        raise ValueError(f"Unknown dtype '{dtype}'. Use one of: {list(DTYPE_MAP)}")

    torch_dtype = DTYPE_MAP[dtype]
    pipeline_class = (
        AutoPipelineForInpainting if enable_inpainting else AutoPipelineForImage2Image
    )

    if checkpoint_path is not None:
        logger.info("Loading pipeline from checkpoint: %s", checkpoint_path)
        pipe = pipeline_class.from_single_file(
            checkpoint_path,
            torch_dtype=torch_dtype,
        )
    else:
        logger.info("Loading pipeline from model ID: %s", model_id)
        pipe = pipeline_class.from_pretrained(
            model_id,
            torch_dtype=torch_dtype,
        )

    if vae_path is not None:
        logger.info("Loading custom VAE from: %s", vae_path)
        from diffusers import AutoencoderKL
        vae = AutoencoderKL.from_single_file(vae_path, torch_dtype=torch_dtype)
        pipe.vae = vae

    pipe = pipe.to(device)

    # Enable memory optimizations when available
    if device == "cuda" and hasattr(pipe, "enable_xformers_memory_efficient_attention"):
        try:
            pipe.enable_xformers_memory_efficient_attention()
            logger.info("Enabled xformers memory-efficient attention")
        except Exception:
            logger.debug("xformers not available, using default attention")

    logger.info(
        "Pipeline loaded: device=%s, dtype=%s, class=%s",
        device, dtype, type(pipe).__name__,
    )
    return pipe
