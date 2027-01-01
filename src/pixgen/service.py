"""Shared generate/refine/inpaint/upscale operations used by the CLI and the web app."""

from __future__ import annotations

import random

from PIL import Image

from . import engine, gallery, sizes


def generate_image(
    prompt: str,
    seed: int | None = None,
    steps: int = 1,
    style: str | None = None,
    model: str = "turbo",
    negative_prompt: str | None = None,
    size: str | None = None,
    color: bool = False,
    on_progress=None,
) -> gallery.Entry:
    prompt = engine.compose_prompt(prompt, style)
    seed = seed if seed is not None else random.randrange(2**32)
    preset = sizes.get_size(size)
    entry = gallery.make_entry(
        prompt=prompt, parent=None, seed=seed, steps=steps,
        width=preset.out_width, height=preset.out_height,
    )
    if model == "lcm":
        image = engine.generate_detailed(
            prompt, seed=seed, steps=steps, negative_prompt=negative_prompt,
            size=preset, color=color, on_progress=on_progress,
        )
    else:
        image = engine.generate(
            prompt, seed=seed, steps=steps,
            size=preset, color=color, on_progress=on_progress,
        )
    gallery.GALLERY_DIR.mkdir(exist_ok=True)
    image.save(entry.path)
    gallery.add_entry(entry)
    return entry


def refine_image(
    image_id: str,
    prompt: str,
    seed: int | None = None,
    steps: int = 2,
    strength: float = 0.6,
    on_progress=None,
) -> gallery.Entry:
    parent = gallery.get_entry(image_id)
    seed = seed if seed is not None else random.randrange(2**32)
    full_prompt = f"{parent.prompt}, {prompt}"
    entry = gallery.make_entry(
        prompt=full_prompt, parent=parent.id, seed=seed, steps=steps,
        width=parent.width, height=parent.height,
    )
    source = Image.open(parent.path)
    image = engine.refine(source, full_prompt, seed=seed, steps=steps, strength=strength, on_progress=on_progress)
    image.save(entry.path)
    gallery.add_entry(entry)
    return entry


def inpaint_image(
    image_id: str,
    prompt: str,
    box: tuple[float, float, float, float],
    seed: int | None = None,
    steps: int = 4,
    on_progress=None,
) -> gallery.Entry:
    parent = gallery.get_entry(image_id)
    seed = seed if seed is not None else random.randrange(2**32)
    x, y, w, h = box
    x, y = min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0)
    w, h = min(max(w, 0.01), 1.0 - x), min(max(h, 0.01), 1.0 - y)
    full_prompt = f"{parent.prompt}, {prompt}"
    entry = gallery.make_entry(
        prompt=full_prompt, parent=parent.id, seed=seed, steps=steps,
        width=parent.width, height=parent.height,
    )
    source = Image.open(parent.path)
    image = engine.inpaint(source, (x, y, w, h), full_prompt, seed=seed, steps=steps, on_progress=on_progress)
    image.save(entry.path)
    gallery.add_entry(entry)
    return entry


def upscale_image(
    image_id: str,
    prompt: str | None = None,
    seed: int | None = None,
    steps: int = 20,
    on_progress=None,
) -> gallery.Entry:
    parent = gallery.get_entry(image_id)
    prompt = prompt or parent.prompt
    seed = seed if seed is not None else random.randrange(2**32)
    source = Image.open(parent.path)
    if max(source.size) >= 512:
        raise ValueError(f"{image_id} is already {source.size[0]}px — upscale is for the small 200x200 masters")
    entry = gallery.make_entry(
        prompt=prompt, parent=parent.id, seed=seed, steps=steps,
        width=source.size[0] * 4, height=source.size[1] * 4,
    )
    image = engine.upscale(source, prompt, seed=seed, steps=steps, on_progress=on_progress)
    image.save(entry.path)
    gallery.add_entry(entry)
    return entry
