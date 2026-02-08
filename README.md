# Stable Diffusion Image-to-Image Generation

> Transform existing images using Stable Diffusion with text-guided denoising, inpainting, and batch processing.

## Overview

### What is this?

This workflow takes an existing image and transforms it based on a text prompt using Stable Diffusion. Instead of generating from pure noise (like text-to-image), it encodes your input image into latent space, adds a controlled amount of noise, and then denoises it guided by your prompt. The result is a modified version of your original image that follows the text description while preserving the overall structure.

### Why use this?

Manual image editing is slow and requires specialized skills. This workflow lets you modify images — change styles, replace objects, fix regions, or process entire folders — using natural language descriptions. It handles the entire pipeline from input loading through mask processing, latent-space manipulation, and output composition.

### When to use this?

Use this workflow when you have an existing image that you want to:

- **Restyle**: Apply artistic styles (oil painting, watercolor, anime) to photographs
- **Edit regions**: Regenerate specific parts of an image using inpainting masks
- **Vary compositions**: Create variations of an image with different details
- **Batch process**: Apply consistent transformations across many images

**Example use cases:**
- Converting a sketch into a photorealistic rendering
- Replacing the background of a portrait while keeping the subject
- Removing unwanted objects from a photo by masking and inpainting
- Applying a consistent artistic style to a batch of product photos

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA-capable GPU with 6+ GB VRAM (or CPU with 16+ GB RAM)
- ~5 GB disk space for model weights (downloaded on first run)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-automatic1111-stable-diffusion-webui-image-to-image-generation.git
cd workflow-automatic1111-stable-diffusion-webui-image-to-image-generation
pip install -r requirements.txt
```

### Basic Usage

```bash
# Standard img2img: transform an image with a text prompt
python scripts/run_img2img.py \
    --image input.png \
    --prompt "oil painting of a sunset landscape" \
    --denoising-strength 0.6

# Inpainting: regenerate masked regions
python scripts/run_inpaint.py \
    --image photo.png \
    --mask mask.png \
    --prompt "a fluffy orange cat" \
    --denoising-strength 0.85

# Batch processing: transform all images in a directory
python scripts/run_img2img.py \
    --mode batch \
    --input-dir ./images/ \
    --output-dir ./output/ \
    --prompt "watercolor painting style"
```

---

## Project Structure

```
workflow-automatic1111-stable-diffusion-webui-image-to-image-generation/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default generation parameters
├── src/
│   ├── __init__.py
│   ├── preprocessing/            # Step 1-3: Input handling and mask processing
│   │   ├── __init__.py
│   │   ├── image_loader.py       # Image loading with EXIF correction
│   │   ├── mask_processing.py    # Mask binarization, blur, crop, fill
│   │   └── resize.py             # Resize strategies (crop, fill, stretch)
│   ├── inference/                # Step 3-4: Model loading and denoising
│   │   ├── __init__.py
│   │   ├── model_loader.py       # Diffusion pipeline loading
│   │   └── img2img_pipeline.py   # Pipeline orchestrator
│   ├── postprocessing/           # Step 5: Output composition and saving
│   │   ├── __init__.py
│   │   └── save_output.py        # Image saving with metadata embedding
│   └── utils/
│       ├── __init__.py
│       └── config.py             # YAML config loading and CLI merging
├── scripts/
│   ├── run_img2img.py            # Main entry point (all modes)
│   └── run_inpaint.py            # Convenience inpainting entry point
└── tests/
    ├── __init__.py
    └── test_preprocessing.py     # Unit tests for preprocessing
```

**Why this structure?** The code is organized by pipeline stage — preprocessing, inference, and postprocessing — mirroring the five execution steps of the workflow. Each module has a single responsibility, making it straightforward to modify one stage (e.g., swap the resize strategy) without touching others.

---

## Configuration

All parameters can be set via the YAML config file, CLI flags, or both (CLI flags override config values).

### Key Parameters

| Parameter | Description | Default | CLI Flag |
|-----------|-------------|---------|----------|
| `denoising_strength` | How much to change the input image (0.0 = no change, 1.0 = generate from scratch) | `0.75` | `--denoising-strength` |
| `cfg_scale` | How closely to follow the prompt (higher = stricter) | `7.0` | `--cfg-scale` |
| `num_inference_steps` | Number of denoising steps (more = higher quality, slower) | `50` | `--steps` |
| `width` / `height` | Output image dimensions | `512` | `--width` / `--height` |
| `seed` | Random seed for reproducibility (-1 = random) | `-1` | `--seed` |
| `resize_mode` | How to fit the input to target dimensions | `0` | `--resize-mode` |
| `mask_blur` | Gaussian blur radius for mask edges (inpainting) | `4` | `--mask-blur` |
| `inpainting_fill` | What to fill masked regions with before denoising | `1` (original) | `--inpainting-fill` |

### Denoising Strength Guide

| Value | Effect |
|-------|--------|
| `0.0 - 0.3` | Subtle changes — color adjustments, minor style shifts |
| `0.3 - 0.6` | Moderate changes — noticeable style transfer, composition preserved |
| `0.6 - 0.8` | Strong changes — significant transformation, structure partially preserved |
| `0.8 - 1.0` | Near-total regeneration — only vague composition from input remains |

### Resize Modes

| Mode | Name | Behavior |
|------|------|----------|
| `0` | Just Resize | Stretch/squash to exact dimensions (may distort) |
| `1` | Crop and Resize | Preserve aspect ratio, center-crop to fit |
| `2` | Resize and Fill | Preserve aspect ratio, pad borders with blurred content |

### Inpainting Fill Modes

| Mode | Name | Best For |
|------|------|----------|
| `0` | Fill (blur) | General inpainting — fills with blurred surrounding content |
| `1` | Original | Preserving texture — keeps original pixels as starting point |
| `2` | Latent Noise | Creative fills — starts from random noise in latent space |
| `3` | Latent Nothing | Minimal influence — zeros in latent space |

---

## Detailed Usage

### Step-by-Step Guide

The img2img workflow follows five stages:

1. **Input image selection and mode configuration** — Load your image and choose a processing mode (standard, inpaint, or batch)
2. **Prompt and parameter configuration** — Set the text prompt, denoising strength, and other generation parameters
3. **Image preprocessing and latent encoding** — Resize the image, process the mask (if inpainting), encode into latent space via the VAE encoder
4. **Noise addition and guided denoising** — Add noise proportional to denoising strength, then denoise with CFG guidance from the text prompt
5. **VAE decoding and output composition** — Decode latents back to pixel space, composite inpainted regions, save with metadata

### Full Resolution Inpainting

For higher detail when inpainting small regions, use `--inpaint-full-res`:

```bash
python scripts/run_inpaint.py \
    --image photo.png \
    --mask mask.png \
    --prompt "a red rose" \
    --inpaint-full-res \
    --inpaint-full-res-padding 64
```

This crops to the masked region, processes it at full target resolution, then composites it back — resulting in more detail than processing the entire image.

### Using a Custom Model

```bash
# From Hugging Face
python scripts/run_img2img.py \
    --model-id "stabilityai/stable-diffusion-2-1" \
    --image input.png \
    --prompt "a painting"

# From a local checkpoint file
python scripts/run_img2img.py \
    --checkpoint ./models/my_model.safetensors \
    --image input.png \
    --prompt "a painting"
```

### Running on CPU

```bash
python scripts/run_img2img.py \
    --device cpu \
    --dtype float32 \
    --image input.png \
    --prompt "a sketch"
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The codebase uses type hints throughout and follows standard Python formatting conventions. All public functions have docstrings with Args/Returns documentation.

---

## References

- [AUTOMATIC1111 Stable Diffusion WebUI](https://github.com/AUTOMATIC1111/stable-diffusion-webui) — Original implementation this workflow is based on
- [Stable Diffusion WebUI Wiki](https://github.com/AUTOMATIC1111/stable-diffusion-webui/wiki) — Documentation for the original WebUI
- [Hugging Face Diffusers](https://huggingface.co/docs/diffusers/) — Pipeline library used for model loading and inference
- [Stable Diffusion Paper](https://arxiv.org/abs/2112.10752) — "High-Resolution Image Synthesis with Latent Diffusion Models"

---

## License

MIT
