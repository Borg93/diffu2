"""A sample's paper alone (diffu_moss.paper): thin dark strokes take the paper round them, the unwritten paper and a
dark band wider than a stroke stay; a crop's writing alone: the strokes stay dark on a ground gone white, the band too."""

from __future__ import annotations

import pytest
import torch

from diffu_moss.paper import ink_mask, ink_only, paper_only

PAPER = (0.86, 0.80, 0.66)


@pytest.fixture
def written_page() -> torch.Tensor:
    """Grainy cream paper ``[1, 3, 160, 240]`` in [-1, 1]: three written lines 4 px thick and a dark edge 50 px wide."""
    generator = torch.Generator().manual_seed(0)
    page = torch.tensor(PAPER).view(1, 3, 1, 1) + 0.02 * torch.randn(1, 3, 160, 240, generator=generator)
    for row in (30, 70, 110):
        page[:, :, row : row + 4, 70:220] = 0.15
    page[:, :, :, :50] = 0.2
    return page.clamp(0, 1) * 2 - 1


def test_paper_only_fills_the_strokes_with_the_paper_round_them_and_keeps_the_rest(written_page: torch.Tensor) -> None:
    paper = (paper_only(written_page) + 1) / 2
    before = (written_page + 1) / 2

    strokes = paper[:, :, 70:74, 80:210].mean((0, 2, 3))
    assert torch.allclose(strokes, torch.tensor(PAPER), atol=0.03)  # the line is paper now
    assert paper[:, :, 70:74, 80:210].std() > 0.005  # with a grain, not a flat fill
    assert torch.equal(paper[:, :, 140:, 100:], before[:, :, 140:, 100:])  # unwritten paper as it was
    assert paper[:, :, :, :30].mean() < 0.3  # the dark edge, wider than a stroke, is no writing


def test_ink_mask_marks_the_strokes_and_not_the_grain(written_page: torch.Tensor) -> None:
    ink = ink_mask((written_page + 1) / 2)

    assert ink[:, :, 30:34, 80:210].min() == 1
    assert ink[:, :, 140:, 100:].max() == 0


def test_paper_only_refuses_what_is_not_one_rgb_image() -> None:
    with pytest.raises(ValueError, match="one RGB image"):
        paper_only(torch.zeros(3, 16, 16))


def test_ink_only_keeps_the_strokes_dark_on_a_white_ground_and_whitens_the_paper_and_the_edge(
    written_page: torch.Tensor,
) -> None:
    ink = (ink_only(written_page) + 1) / 2

    assert ink[:, :, 70:74, 80:210].mean() < 0.3  # the line is written still
    assert ink[:, :, 140:, 100:].min() == 1  # the unwritten paper is flat white, its colour and grain gone
    assert ink[:, :, :, :30].mean() > 0.95  # and the dark edge, which is no writing
