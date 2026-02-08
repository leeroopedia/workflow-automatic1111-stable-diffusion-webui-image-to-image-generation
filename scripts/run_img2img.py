#!/usr/bin/env python3
"""
Image-to-Image Generation — Main Entry Point

Transform an existing image using Stable Diffusion with text-guided denoising.
Supports standard img2img, inpainting with masks, and batch processing.

Usage:
    # Standard img2img
    python scripts/run_img2img.py --image input.png --prompt "oil painting style"

    # Inpainting with a mask
    python scripts/run_img2img.py --image input.png --mask mask.png \\
        --prompt "a cat sitting on a bench" --denoising-strength 0.85

    # Batch processing
    python scripts/run_img2img.py --mode batch --input-dir ./images/ \\
        --output-dir ./output/ --prompt "watercolor painting"

    # Using a config file
    python scripts/run_img2img.py --config config/default.yaml --image photo.jpg
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.inference.img2img_pipeline import (
    GenerationParams,
    Img2ImgPipeline,
    InpaintingParams,
)
from src.inference.model_loader import load_pipeline
from src.postprocessing.save_output import save_image
from src.preprocessing.image_loader import load_image, load_image_pair
from src.utils.config import load_config, merge_config_with_args

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Config
    parser.add_argument(
        "--config", type=str, default="config/default.yaml",
        help="Path to YAML configuration file (default: config/default.yaml)",
    )

    # Input
    parser.add_argument("--image", type=str, help="Path to input image")
    parser.add_argument("--mask", type=str, help="Path to inpainting mask (white = regenerate)")
    parser.add_argument(
        "--mode", type=str, choices=["img2img", "inpaint", "batch"],
        help="Processing mode (default: auto-detected from arguments)",
    )

    # Generation
    parser.add_argument("--prompt", type=str, help="Text prompt for generation")
    parser.add_argument("--negative-prompt", type=str, help="Negative prompt")
    parser.add_argument("--width", type=int, help="Output width (default: 512)")
    parser.add_argument("--height", type=int, help="Output height (default: 512)")
    parser.add_argument("--steps", type=int, help="Number of inference steps (default: 50)")
    parser.add_argument("--cfg-scale", type=float, help="CFG guidance scale (default: 7.0)")
    parser.add_argument(
        "--denoising-strength", type=float,
        help="Denoising strength 0.0-1.0 (default: 0.75). "
             "Lower = preserve more of input, higher = more creative freedom",
    )
    parser.add_argument("--seed", type=int, help="Random seed (-1 for random)")
    parser.add_argument("--sampler", type=str, help="Sampler name")

    # Model
    parser.add_argument("--model-id", type=str, help="Hugging Face model ID")
    parser.add_argument("--checkpoint", type=str, help="Path to local checkpoint file")
    parser.add_argument("--vae", type=str, help="Path to custom VAE file")
    parser.add_argument(
        "--dtype", type=str, choices=["float16", "float32", "bfloat16"],
        help="Model precision (default: float16)",
    )
    parser.add_argument(
        "--device", type=str, choices=["cuda", "cpu", "mps"],
        help="Compute device (default: cuda)",
    )

    # Inpainting
    parser.add_argument("--mask-blur", type=int, help="Mask blur radius (default: 4)")
    parser.add_argument(
        "--inpainting-fill", type=int, choices=[0, 1, 2, 3],
        help="Fill mode: 0=blur, 1=original, 2=latent noise, 3=latent nothing",
    )
    parser.add_argument("--inpaint-full-res", action="store_true", default=None,
                        help="Process masked region at full resolution")
    parser.add_argument("--inpaint-full-res-padding", type=int,
                        help="Padding around masked region in pixels")
    parser.add_argument("--mask-invert", action="store_true", default=None,
                        help="Invert the mask")

    # Resize
    parser.add_argument(
        "--resize-mode", type=int, choices=[0, 1, 2],
        help="Resize strategy: 0=just resize, 1=crop and resize, 2=resize and fill",
    )

    # Batch
    parser.add_argument("--input-dir", type=str, help="Input directory for batch mode")
    parser.add_argument("--output-dir", type=str, help="Output directory")
    parser.add_argument("--mask-dir", type=str, help="Mask directory for batch inpainting")

    # Output
    parser.add_argument("--output-format", type=str, choices=["png", "jpg", "webp"],
                        help="Output image format")

    return parser.parse_args()


def detect_mode(args: argparse.Namespace, config: dict) -> str:
    """Auto-detect the processing mode from provided arguments."""
    if args.mode:
        return args.mode

    mode_val = config.get("input", {}).get("mode", 0)
    if mode_val == 3 or args.input_dir or config.get("batch", {}).get("input_dir"):
        return "batch"
    if args.mask or config.get("input", {}).get("mask_path"):
        return "inpaint"
    return "img2img"


def main() -> None:
    args = parse_args()

    # Load and merge configuration
    config_path = Path(args.config)
    if config_path.exists():
        config = load_config(str(config_path))
    else:
        logger.warning("Config file not found: %s — using defaults", args.config)
        config = {}

    cli_args = {k: v for k, v in vars(args).items() if v is not None and k != "config"}
    config = merge_config_with_args(config, cli_args)

    mode = detect_mode(args, config)
    logger.info("Mode: %s", mode)

    # Build parameter objects from merged config
    gen_cfg = config.get("generation", {})
    gen_params = GenerationParams(
        prompt=gen_cfg.get("prompt", "a photograph"),
        negative_prompt=gen_cfg.get("negative_prompt", ""),
        width=gen_cfg.get("width", 512),
        height=gen_cfg.get("height", 512),
        num_inference_steps=gen_cfg.get("num_inference_steps", 50),
        cfg_scale=gen_cfg.get("cfg_scale", 7.0),
        denoising_strength=gen_cfg.get("denoising_strength", 0.75),
        seed=gen_cfg.get("seed", -1),
        batch_size=gen_cfg.get("batch_size", 1),
        sampler=gen_cfg.get("sampler", "euler_a"),
    )

    inpaint_cfg = config.get("inpainting", {})
    inpaint_params = InpaintingParams(
        mask_blur=inpaint_cfg.get("mask_blur", 4),
        inpainting_fill=inpaint_cfg.get("inpainting_fill", 1),
        inpaint_full_res=inpaint_cfg.get("inpaint_full_res", True),
        inpaint_full_res_padding=inpaint_cfg.get("inpaint_full_res_padding", 32),
        mask_invert=inpaint_cfg.get("mask_invert", False),
    )

    model_cfg = config.get("model", {})
    output_cfg = config.get("output", {})
    output_dir = output_cfg.get("dir", "output")

    # Override output_dir from batch config if in batch mode
    if mode == "batch":
        output_dir = config.get("batch", {}).get("output_dir") or output_dir

    # Load the diffusion pipeline
    enable_inpainting = mode == "inpaint"
    pipe = load_pipeline(
        model_id=model_cfg.get("model_id", "stable-diffusion-v1-5/stable-diffusion-v1-5"),
        checkpoint_path=model_cfg.get("checkpoint_path"),
        vae_path=model_cfg.get("vae_path"),
        dtype=model_cfg.get("dtype", "float16"),
        device=model_cfg.get("device", "cuda"),
        enable_inpainting=enable_inpainting,
    )

    pipeline = Img2ImgPipeline(pipe=pipe, device=model_cfg.get("device", "cuda"))

    if mode == "batch":
        input_dir = config.get("batch", {}).get("input_dir")
        mask_dir = config.get("batch", {}).get("mask_dir")
        if not input_dir:
            logger.error("Batch mode requires --input-dir")
            sys.exit(1)

        results = pipeline.generate_batch(
            input_dir=input_dir,
            gen_params=gen_params,
            output_dir=output_dir,
            mask_dir=mask_dir,
            inpaint_params=inpaint_params,
            resize_mode=config.get("input", {}).get("resize_mode", 0),
        )
        logger.info("Batch processing complete: %d images processed", len(results))

    else:
        # Single image mode (img2img or inpaint)
        image_path = config.get("input", {}).get("image_path")
        mask_path = config.get("input", {}).get("mask_path")

        if not image_path:
            logger.error("Provide an input image via --image or config file")
            sys.exit(1)

        image, mask = load_image_pair(image_path, mask_path)

        result = pipeline.generate(
            image=image,
            gen_params=gen_params,
            mask=mask,
            inpaint_params=inpaint_params,
            resize_mode=config.get("input", {}).get("resize_mode", 0),
        )

        # Save output images
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        for i, img in enumerate(result.images):
            filename = f"img2img_{result.seed}_{i}"
            save_image(
                image=img,
                output_dir=output_dir,
                filename=filename,
                parameters=result.parameters,
                format=output_cfg.get("format", "png"),
                quality=output_cfg.get("quality", 95),
                save_metadata=output_cfg.get("save_metadata", True),
            )

    logger.info("Done.")


if __name__ == "__main__":
    main()
