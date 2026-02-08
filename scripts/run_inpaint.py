#!/usr/bin/env python3
"""
Inpainting — Convenience Entry Point

Regenerate specific regions of an image using a mask. White pixels in the
mask indicate areas to regenerate; black pixels are preserved.

This is a convenience wrapper around run_img2img.py with inpainting defaults.

Usage:
    python scripts/run_inpaint.py --image photo.png --mask mask.png \\
        --prompt "a golden retriever" --denoising-strength 0.9

    python scripts/run_inpaint.py --image photo.png --mask mask.png \\
        --prompt "blue sky with clouds" --inpaint-full-res \\
        --inpaint-full-res-padding 64
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.inference.img2img_pipeline import (
    GenerationParams,
    Img2ImgPipeline,
    InpaintingParams,
)
from src.inference.model_loader import load_pipeline
from src.postprocessing.save_output import save_image
from src.preprocessing.image_loader import load_image_pair

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--image", type=str, required=True, help="Input image path")
    parser.add_argument("--mask", type=str, required=True,
                        help="Mask image path (white = regenerate)")
    parser.add_argument("--prompt", type=str, required=True, help="Text prompt")
    parser.add_argument("--negative-prompt", type=str, default="blurry, low quality",
                        help="Negative prompt")
    parser.add_argument("--denoising-strength", type=float, default=0.85,
                        help="Denoising strength (default: 0.85)")
    parser.add_argument("--steps", type=int, default=50, help="Inference steps")
    parser.add_argument("--cfg-scale", type=float, default=7.0, help="CFG scale")
    parser.add_argument("--seed", type=int, default=-1, help="Random seed")
    parser.add_argument("--width", type=int, default=512, help="Output width")
    parser.add_argument("--height", type=int, default=512, help="Output height")
    parser.add_argument("--mask-blur", type=int, default=4, help="Mask blur radius")
    parser.add_argument("--inpainting-fill", type=int, default=1, choices=[0, 1, 2, 3],
                        help="Fill: 0=blur, 1=original, 2=latent noise, 3=latent nothing")
    parser.add_argument("--inpaint-full-res", action="store_true",
                        help="Process masked region at full resolution")
    parser.add_argument("--inpaint-full-res-padding", type=int, default=32,
                        help="Padding around masked region")
    parser.add_argument("--mask-invert", action="store_true", help="Invert the mask")
    parser.add_argument("--model-id", type=str,
                        default="stable-diffusion-v1-5/stable-diffusion-v1-5")
    parser.add_argument("--device", type=str, default="cuda",
                        choices=["cuda", "cpu", "mps"])
    parser.add_argument("--output-dir", type=str, default="output",
                        help="Output directory")

    args = parser.parse_args()

    image, mask = load_image_pair(args.image, args.mask)

    pipe = load_pipeline(
        model_id=args.model_id,
        device=args.device,
        enable_inpainting=True,
    )

    pipeline = Img2ImgPipeline(pipe=pipe, device=args.device)

    gen_params = GenerationParams(
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        width=args.width,
        height=args.height,
        num_inference_steps=args.steps,
        cfg_scale=args.cfg_scale,
        denoising_strength=args.denoising_strength,
        seed=args.seed,
    )

    inpaint_params = InpaintingParams(
        mask_blur=args.mask_blur,
        inpainting_fill=args.inpainting_fill,
        inpaint_full_res=args.inpaint_full_res,
        inpaint_full_res_padding=args.inpaint_full_res_padding,
        mask_invert=args.mask_invert,
    )

    result = pipeline.generate(
        image=image,
        gen_params=gen_params,
        mask=mask,
        inpaint_params=inpaint_params,
    )

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    for i, img in enumerate(result.images):
        save_image(
            image=img,
            output_dir=args.output_dir,
            filename=f"inpaint_{result.seed}_{i}",
            parameters=result.parameters,
        )

    logger.info("Inpainting complete. Seed: %d", result.seed)


if __name__ == "__main__":
    main()
