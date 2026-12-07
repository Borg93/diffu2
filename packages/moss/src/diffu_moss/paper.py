"""A sample page with its writing taken out: its paper alone (colour, grain, stains, the book's edge), for a sample that
gives a page its paper while each region's crop gives it its hand (``diffu-moss-cache-region-crops --paper-sample``);
and a crop with its paper taken out: its writing alone on a flat white ground (``--ink-crops``).

A sample holding its writing gives a DiT the hand too, so a DiT trained on it beside region crops never reads the
crops' hand (``docs/MOSS_RUNS.md``, 3 Dec 2026); a crop holding its paper gives the paper too, so the drawn paper
follows the crops as much as the paper sample (7 Dec 2026). In torch, so it runs on the GPU that encodes the images.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor

STROKE = 31  # px: writing is thinner than this, a book's edge or a stain wider
INK_DARKER = 10 / 255  # a written pixel is at least this much darker than the paper round it
INK_SPREADS = 3.5  # and this many robust deviations of the paper's own grain
INK_GROWN = 9  # px: the ink's mask grown over the strokes' soft edges
NEAR_SIGMAS = (12.0, 40.0)  # px: how far the unwritten paper that fills a stroke is looked for, nearest first
ENOUGH_PAPER = 0.05  # the share of unwritten paper within reach that a fill needs
GRAIN_SIGMA = 3.0  # px: the paper's grain is what a blur this wide takes away
GREY = (0.299, 0.587, 0.114)


def _blurred(image: Tensor, sigma: float) -> Tensor:
    """``image`` ``[B, C, H, W]`` under a Gaussian of ``sigma`` px, its edges mirrored."""
    radius = max(1, min(round(3 * sigma), min(image.shape[-2:]) - 1))
    offsets = torch.arange(-radius, radius + 1, device=image.device, dtype=image.dtype)
    kernel = torch.exp(-(offsets**2) / (2 * sigma**2))
    kernel = (kernel / kernel.sum()).expand(image.shape[1], 1, -1)
    rows = F.conv2d(F.pad(image, (radius, radius, 0, 0), mode="reflect"), kernel[:, :, None], groups=image.shape[1])
    return F.conv2d(F.pad(rows, (0, 0, radius, radius), mode="reflect"), kernel[..., None], groups=image.shape[1])


def _widest(image: Tensor, size: int) -> Tensor:
    """Each pixel's largest value within a square of ``size`` px (odd) round it."""
    return F.max_pool2d(image, size, stride=1, padding=size // 2)


def _closed(image: Tensor, size: int) -> Tensor:
    """``image`` with whatever is darker than its surroundings and thinner than ``size`` px filled in (a closing)."""
    return -_widest(-_widest(image, size), size)


def ink_mask(pixels: Tensor) -> Tensor:
    """Where ``pixels`` (``[1, 3, H, W]`` in [0, 1]) are written on, ``[1, 1, H, W]`` of 0 and 1: darker than the
    paper round them by more than the paper's own grain, grown over the strokes' edges."""
    grey = (pixels * pixels.new_tensor(GREY).view(1, 3, 1, 1)).sum(1, keepdim=True)
    darker = _blurred(_closed(grey, STROKE), STROKE / 6) - _blurred(grey, 1.0)
    middle = darker.median()
    spread = 1.4826 * (darker - middle).abs().median()
    ink = (darker > middle + torch.clamp(INK_SPREADS * spread, min=INK_DARKER)).to(pixels.dtype)
    return _widest(ink, INK_GROWN)


def paper_only(pixels: Tensor, *, seed: int = 0) -> Tensor:
    """``pixels`` (an image ``[1, 3, H, W]`` in [-1, 1]) with its writing taken out: each written pixel takes the mean
    of the unwritten paper near it and the grain of an unwritten pixel drawn by ``seed``; what is wider than a stroke
    (the book's edge, a stain, a shadow) and every unwritten pixel stay as they are.

    Raises:
        ValueError: If ``pixels`` is not one RGB image.
    """
    if pixels.dim() != 4 or pixels.shape[:2] != (1, 3):
        raise ValueError(f"paper_only takes one RGB image [1, 3, H, W], not {list(pixels.shape)}")
    image = (pixels.float() + 1) / 2
    ink = ink_mask(image)
    clear = 1 - ink
    filled = _blurred(_closed(image, STROKE), 25.0)  # where no unwritten paper is within reach
    for sigma in reversed(NEAR_SIGMAS):
        reach = _blurred(clear, sigma)
        near = _blurred(image * clear, sigma) / reach.clamp(min=1e-3)
        filled = torch.where(reach > ENOUGH_PAPER, near, filled)
    quiet = (-_widest(-clear, 5)).flatten().nonzero().flatten()  # unwritten pixels away from any stroke
    if quiet.numel():
        generator = torch.Generator().manual_seed(seed)
        drawn = torch.randint(quiet.numel(), (image.shape[2] * image.shape[3],), generator=generator)
        picked = quiet[drawn.to(quiet.device)]
        grain = (image - _blurred(image, GRAIN_SIGMA)).flatten(2)
        filled = filled + grain[:, :, picked].view_as(image)
    soft = _blurred(ink, 2.0)
    return ((image * (1 - soft) + filled * soft).clamp(0, 1) * 2 - 1).to(pixels.dtype)


def ink_only(pixels: Tensor) -> Tensor:
    """``pixels`` (an image ``[1, 3, H, W]`` in [-1, 1]) with its paper taken out: each written pixel keeps how much
    darker than the paper under it and of what hue it is (its value over :func:`paper_only`'s paper there), on a flat
    white ground; the unwritten paper, and what is wider than a stroke (the book's edge, a stain), are white.

    Raises:
        ValueError: If ``pixels`` is not one RGB image.
    """
    paper = _blurred((paper_only(pixels).float() + 1) / 2, GRAIN_SIGMA)
    image = (pixels.float() + 1) / 2
    strokes = (image / paper.clamp(min=0.05)).clamp(0, 1)
    soft = _blurred(ink_mask(image), 2.0)
    return ((1 - soft * (1 - strokes)) * 2 - 1).to(pixels.dtype)
