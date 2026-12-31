"""Image generation engine: SD-Turbo on local CPU.

All pipelines are derived from one base pipeline via `from_pipe`, so the
model weights are loaded into memory only once.
"""

from __future__ import annotations

import torch
from diffusers import (
    AutoPipelineForImage2Image,
    AutoPipelineForInpainting,
    AutoPipelineForText2Image,
    StableDiffusionUpscalePipeline,
)
from PIL import Image, ImageDraw
from transformers import CLIPTokenizer

from . import styles

MODEL_ID = "stabilityai/sd-turbo"
LCM_MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
LCM_LORA_ID = "latent-consistency/lcm-lora-sdv1-5"
UPSCALER_ID = "stabilityai/stable-diffusion-x4-upscaler"
MODEL_SIZE = 512  # both models' native resolution
OUTPUT_SIZE = 200  # final image size, per project spec
MAX_PROMPT_TOKENS = 75  # CLIP only reads the first 77 (incl. 2 special tokens)

_txt2img = None
_img2img = None
_inpaint = None
_upscaler = None
_lcm = None
_tokenizer = None


def _load_txt2img():
    global _txt2img
    if _txt2img is None:
        _txt2img = AutoPipelineForText2Image.from_pretrained(
            MODEL_ID, torch_dtype=torch.float32
        )
        _txt2img.set_progress_bar_config(disable=True)
    return _txt2img


def _load_img2img():
    global _img2img
    if _img2img is None:
        _img2img = AutoPipelineForImage2Image.from_pipe(_load_txt2img())
        _img2img.set_progress_bar_config(disable=True)
    return _img2img


def _load_inpaint():
    global _inpaint
    if _inpaint is None:
        _inpaint = AutoPipelineForInpainting.from_pipe(_load_txt2img())
        _inpaint.set_progress_bar_config(disable=True)
    return _inpaint


def _load_upscaler():
    global _upscaler
    if _upscaler is None:
        _upscaler = StableDiffusionUpscalePipeline.from_pretrained(
            UPSCALER_ID, torch_dtype=torch.float32
        )
        _upscaler.set_progress_bar_config(disable=True)
    return _upscaler


def _load_tokenizer():
    global _tokenizer
    if _tokenizer is None:
        _tokenizer = CLIPTokenizer.from_pretrained(MODEL_ID, subfolder="tokenizer")
    return _tokenizer


def _clip(prompt: str, max_tokens: int = MAX_PROMPT_TOKENS) -> str:
    """Truncate a prompt to what CLIP actually reads (the pipeline would
    silently cut the tail otherwise)."""
    tok = _load_tokenizer()
    ids = tok(prompt, add_special_tokens=False)["input_ids"]
    if len(ids) <= max_tokens:
        return prompt
    return tok.decode(ids[:max_tokens], skip_special_tokens=True)


def compose_prompt(prompt: str, style: str | None = None) -> str:
    """Build the final prompt: style descriptors first (they matter most),
    then the user prompt, truncated to CLIP's token budget."""
    suffix = styles.STYLES.get(style or "none", "")
    full = f"{suffix}, {prompt}" if suffix else prompt
    return _clip(full)


def _load_lcm():
    """SD 1.5 + LCM-LoRA: slower than turbo (guidance doubles UNet passes)
    but supports negative prompts and follows prompts more closely."""
    global _lcm
    if _lcm is None:
        from diffusers import LCMScheduler

        pipe = AutoPipelineForText2Image.from_pretrained(LCM_MODEL_ID, torch_dtype=torch.float32)
        pipe.scheduler = LCMScheduler.from_pretrained(LCM_MODEL_ID, subfolder="scheduler")
        pipe.load_lora_weights(LCM_LORA_ID)
        pipe.set_progress_bar_config(disable=True)
        _lcm = pipe
    return _lcm


def loaded_models() -> list[str]:
    """Which model weights are currently in memory (for diagnostics)."""
    names = []
    if _txt2img is not None:
        names.append("sd-turbo")
    if _lcm is not None:
        names.append("sd15-lcm")
    if _upscaler is not None:
        names.append("x4-upscaler")
    return names


def _step_reporter(on_progress, fallback_steps: int):
    """Build a callback_on_step_end that reports (done_steps, total_steps)."""
    if on_progress is None:
        return None

    def report(pipe, step_index, timestep, callback_kwargs):
        timesteps = getattr(pipe.scheduler, "timesteps", None)
        total = len(timesteps) if timesteps is not None else fallback_steps
        on_progress(step_index + 1, total)
        return callback_kwargs

    return report


def _finish(image: Image.Image) -> Image.Image:
    """Downscale to 200x200 and convert to black & white (grayscale)."""
    return image.convert("L").resize((OUTPUT_SIZE, OUTPUT_SIZE), Image.LANCZOS)


def generate(prompt: str, seed: int, steps: int = 1, on_progress=None) -> Image.Image:
    pipe = _load_txt2img()
    result = pipe(
        prompt=_clip(prompt),
        num_inference_steps=steps,
        guidance_scale=0.0,
        height=MODEL_SIZE,
        width=MODEL_SIZE,
        generator=torch.Generator().manual_seed(seed),
        callback_on_step_end=_step_reporter(on_progress, steps),
    )
    return _finish(result.images[0])


def generate_detailed(
    prompt: str,
    seed: int,
    steps: int = 4,
    guidance: float = 1.8,
    negative_prompt: str | None = None,
    on_progress=None,
) -> Image.Image:
    """Higher-quality generation via SD 1.5 + LCM-LoRA.

    guidance > 1 enables negative prompts but doubles the UNet work per step,
    so expect roughly 2x the time of a turbo run with the same step count.
    """
    pipe = _load_lcm()
    result = pipe(
        prompt=_clip(prompt),
        negative_prompt=_clip(negative_prompt) if negative_prompt else None,
        num_inference_steps=steps,
        guidance_scale=guidance,
        height=MODEL_SIZE,
        width=MODEL_SIZE,
        generator=torch.Generator().manual_seed(seed),
        callback_on_step_end=_step_reporter(on_progress, steps),
    )
    return _finish(result.images[0])


def refine(source: Image.Image, prompt: str, seed: int, steps: int = 2, strength: float = 0.6, on_progress=None) -> Image.Image:
    pipe = _load_img2img()
    init = source.convert("RGB").resize((MODEL_SIZE, MODEL_SIZE), Image.LANCZOS)
    result = pipe(
        prompt=_clip(prompt),
        image=init,
        num_inference_steps=steps,
        guidance_scale=0.0,
        strength=strength,
        generator=torch.Generator().manual_seed(seed),
        callback_on_step_end=_step_reporter(on_progress, steps),
    )
    return _finish(result.images[0])


def inpaint(source: Image.Image, box: tuple[float, float, float, float], prompt: str, seed: int, steps: int = 4, on_progress=None) -> Image.Image:
    """Repaint only the given region of the image.

    `box` is (x, y, width, height) as fractions of the image, 0-1.
    """
    pipe = _load_inpaint()
    init = source.convert("RGB").resize((MODEL_SIZE, MODEL_SIZE), Image.LANCZOS)
    x, y, w, h = box
    rect = (
        round(x * MODEL_SIZE),
        round(y * MODEL_SIZE),
        round((x + w) * MODEL_SIZE),
        round((y + h) * MODEL_SIZE),
    )
    mask = Image.new("L", (MODEL_SIZE, MODEL_SIZE), 0)
    ImageDraw.Draw(mask).rectangle(rect, fill=255)
    result = pipe(
        prompt=_clip(prompt),
        image=init,
        mask_image=mask,
        num_inference_steps=steps,
        guidance_scale=0.0,
        generator=torch.Generator().manual_seed(seed),
        callback_on_step_end=_step_reporter(on_progress, steps),
    )
    return _finish(result.images[0])


def upscale(source: Image.Image, prompt: str, seed: int, steps: int = 20, noise_level: int = 20, on_progress=None) -> Image.Image:
    """Re-render the image at 4x resolution with model-added detail.

    Unlike resize, this synthesizes new fine detail guided by the prompt.
    Slow on CPU (several minutes); result stays grayscale.
    """
    pipe = _load_upscaler()
    init = source.convert("RGB")

    def report(step, timestep, latents):
        if on_progress is not None:
            on_progress(step + 1, steps)

    result = pipe(
        prompt=_clip(prompt),
        image=init,
        num_inference_steps=steps,
        guidance_scale=7.5,
        noise_level=noise_level,
        generator=torch.Generator().manual_seed(seed),
        callback=report if on_progress is not None else None,
        callback_steps=1,
    )
    return result.images[0].convert("L")
