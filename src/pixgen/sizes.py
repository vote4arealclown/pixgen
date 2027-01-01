"""Output size presets, including Instagram and Facebook dimensions.

Each preset defines:
- gen: the latent resolution the model renders at (multiple of 8, kept
  near the model's native 512x512 training resolution for quality)
- out: the exact pixel dimensions of the saved image, matching what each
  social platform expects
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Size:
    gen_width: int
    gen_height: int
    out_width: int
    out_height: int


SIZES: dict[str, Size] = {
    "square":              Size(512, 512, 200, 200),
    "instagram-square":    Size(512, 512, 1080, 1080),
    "instagram-portrait":  Size(448, 576, 1080, 1350),   # 4:5 feed portrait
    "instagram-landscape": Size(576, 304, 1080, 566),    # ~1.91:1 feed landscape
    "instagram-story":     Size(320, 576, 1080, 1920),   # 9:16
    "facebook-post":       Size(576, 304, 1200, 630),    # ~1.91:1 shared post
    "facebook-story":      Size(320, 576, 1080, 1920),   # 9:16
    "facebook-cover":      Size(672, 256, 820, 312),     # ~2.63:1 page cover
}

DEFAULT_SIZE = "square"


def get_size(name: str | None) -> Size:
    """Resolve a preset name (None means the default)."""
    if name is None:
        return SIZES[DEFAULT_SIZE]
    try:
        return SIZES[name]
    except KeyError:
        raise ValueError(f"unknown size {name!r} (see: pixgen sizes)") from None
