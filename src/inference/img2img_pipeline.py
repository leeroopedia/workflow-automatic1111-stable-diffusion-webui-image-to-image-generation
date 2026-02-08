"""
Image-to-image generation pipeline orchestrator.

Coordinates the full img2img workflow: preprocessing, latent encoding,
guided denoising, and output composition. Supports standard img2img,
inpainting, and batch processing modes.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image

from src.preprocessing.image_loader import load_image, load_image_pair
from src.preprocessing.mask_processing import (
    blur_mask,
    create_binary_mask,
    expand_crop_region,
    fill_masked_region,
    get_crop_region,
)
from src.preprocessing.resize import ResizeMode, resize_image

logger = logging.getLogger(__name__)


@dataclass
class GenerationParams:
    """Parameters controlling the img2img generation process."""

    prompt: str = "a photograph of an astronaut riding a horse"
    negative_prompt: str = "blurry, low quality, distorted"
    width: int = 512
    height: int = 512
    num_inference_steps: int = 50
    cfg_scale: float = 7.0
    denoising_strength: float = 0.75
    seed: int = -1
    batch_size: int = 1
    sampler: str = "euler_a"


@dataclass
class InpaintingParams:
    """Parameters specific to inpainting workflows."""

    mask_blur: int = 4
    inpainting_fill: int = 1
    inpaint_full_res: bool = True
    inpaint_full_res_padding: int = 32
    mask_invert: bool = False


@dataclass
class GenerationResult:
    """Result from a single generation call."""

    images: list[Image.Image] = field(default_factory=list)
    seed: int = 0
    prompt: str = ""
    parameters: dict = field(default_factory=dict)


class Img2ImgPipeline:
    """Orchestrates the image-to-image generation workflow.

    This class coordinates the full pipeline from input image loading
    through preprocessing, latent-space manipulation, denoising, and
    output composition.

    Args:
        pipe: A loaded diffusers pipeline (img2img or inpaint).
        device: Target device string.
    """

    def __init__(self, pipe: object, device: str = "cuda") -> None:
        self.pipe = pipe
        self.device = device

    def generate(
        self,
        image: Image.Image,
        gen_params: GenerationParams,
        mask: Optional[Image.Image] = None,
        inpaint_params: Optional[InpaintingParams] = None,
        resize_mode: int = 0,
    ) -> GenerationResult:
        """Run img2img or inpainting generation on a single image.

        Args:
            image: Input RGB image.
            gen_params: Generation parameters (prompt, steps, CFG, etc.).
            mask: Optional grayscale mask for inpainting. White = regenerate.
            inpaint_params: Inpainting-specific parameters. Required if mask
                is provided.
            resize_mode: How to resize the input image to target dimensions.

        Returns:
            GenerationResult with output images and metadata.
        """
        if inpaint_params is None:
            inpaint_params = InpaintingParams()

        # Determine seed
        seed = gen_params.seed
        if seed < 0:
            seed = torch.randint(0, 2**32, (1,)).item()
        generator = torch.Generator(device=self.device).manual_seed(seed)

        logger.info(
            "Generating: prompt=%r, steps=%d, cfg=%.1f, denoise=%.2f, seed=%d",
            gen_params.prompt[:60],
            gen_params.num_inference_steps,
            gen_params.cfg_scale,
            gen_params.denoising_strength,
            seed,
        )

        # Step 1: Resize input image to target dimensions
        image = resize_image(resize_mode, image, gen_params.width, gen_params.height)

        # Step 2: Process mask if provided (inpainting mode)
        overlay_image = None
        paste_coords = None

        if mask is not None:
            mask = create_binary_mask(mask)

            if inpaint_params.mask_invert:
                from PIL import ImageOps
                mask = ImageOps.invert(mask)

            # Apply mask blur
            mask = blur_mask(
                mask,
                blur_x=inpaint_params.mask_blur,
                blur_y=inpaint_params.mask_blur,
            )

            # Full-resolution inpainting: crop to masked region
            if inpaint_params.inpaint_full_res:
                crop_region = get_crop_region(
                    mask, padding=inpaint_params.inpaint_full_res_padding
                )
                if crop_region is not None:
                    crop_region = expand_crop_region(
                        crop_region,
                        gen_params.width,
                        gen_params.height,
                        image.width,
                        image.height,
                    )
                    x1, y1, x2, y2 = crop_region
                    paste_coords = (x1, y1, x2 - x1, y2 - y1)

                    # Save overlay for compositing later
                    overlay_image = image.copy()

                    # Crop image and mask to the masked region
                    image = image.crop(crop_region)
                    image = resize_image(
                        ResizeMode.RESIZE_AND_FILL,
                        image,
                        gen_params.width,
                        gen_params.height,
                    )
                    mask = mask.crop(crop_region)
                    mask = mask.resize(
                        (gen_params.width, gen_params.height), Image.LANCZOS
                    )

            # Apply fill strategy for masked regions
            if inpaint_params.inpainting_fill == 0:
                image = fill_masked_region(image, mask)
            # inpainting_fill == 1: keep original (no modification)
            # Fill modes 2 and 3 (latent noise / latent nothing) are handled
            # by the diffusion pipeline itself

        # Step 3: Run the diffusion pipeline
        pipe_kwargs = {
            "prompt": gen_params.prompt,
            "negative_prompt": gen_params.negative_prompt,
            "image": image,
            "strength": gen_params.denoising_strength,
            "num_inference_steps": gen_params.num_inference_steps,
            "guidance_scale": gen_params.cfg_scale,
            "generator": generator,
        }

        if mask is not None:
            pipe_kwargs["mask_image"] = mask

        output = self.pipe(**pipe_kwargs)
        result_images = output.images

        # Step 4: Composite inpainted region back into original
        if paste_coords is not None and overlay_image is not None:
            px, py, pw, ph = paste_coords
            composited = []
            for img in result_images:
                resized_output = img.resize((pw, ph), Image.LANCZOS)
                final = overlay_image.copy()
                final.paste(resized_output, (px, py))
                composited.append(final)
            result_images = composited

        logger.info("Generation complete: %d image(s) produced", len(result_images))

        return GenerationResult(
            images=result_images,
            seed=seed,
            prompt=gen_params.prompt,
            parameters={
                "negative_prompt": gen_params.negative_prompt,
                "steps": gen_params.num_inference_steps,
                "cfg_scale": gen_params.cfg_scale,
                "denoising_strength": gen_params.denoising_strength,
                "width": gen_params.width,
                "height": gen_params.height,
                "seed": seed,
                "resize_mode": resize_mode,
            },
        )

    def generate_batch(
        self,
        input_dir: str,
        gen_params: GenerationParams,
        output_dir: str = "output",
        mask_dir: Optional[str] = None,
        inpaint_params: Optional[InpaintingParams] = None,
        resize_mode: int = 0,
    ) -> list[GenerationResult]:
        """Process a batch of images from a directory.

        Args:
            input_dir: Directory containing input images.
            gen_params: Generation parameters applied to all images.
            output_dir: Directory for saving output images.
            mask_dir: Optional directory containing per-image masks.
                Masks are matched by filename stem.
            inpaint_params: Inpainting parameters (used if masks are found).
            resize_mode: Image resize strategy.

        Returns:
            List of GenerationResult objects, one per input image.
        """
        from src.preprocessing.image_loader import (
            find_matching_mask,
            list_images_in_directory,
        )
        from src.postprocessing.save_output import save_image

        image_files = list_images_in_directory(input_dir)
        if not image_files:
            logger.warning("No images found in %s", input_dir)
            return []

        Path(output_dir).mkdir(parents=True, exist_ok=True)
        results = []

        for i, img_path in enumerate(image_files):
            logger.info(
                "Processing batch image %d/%d: %s",
                i + 1, len(image_files), img_path.name,
            )

            image = load_image(str(img_path))
            mask = None

            if mask_dir is not None:
                mask_path = find_matching_mask(img_path, mask_dir)
                if mask_path is not None:
                    mask = load_image(str(mask_path), convert_rgb=False)
                    if mask.mode != "L":
                        mask = mask.convert("L")

            result = self.generate(
                image=image,
                gen_params=gen_params,
                mask=mask,
                inpaint_params=inpaint_params,
                resize_mode=resize_mode,
            )

            # Save each output image
            for j, out_img in enumerate(result.images):
                output_name = f"{img_path.stem}_output_{j}"
                save_image(
                    image=out_img,
                    output_dir=output_dir,
                    filename=output_name,
                    parameters=result.parameters,
                )

            results.append(result)

        logger.info("Batch complete: processed %d images", len(results))
        return results
