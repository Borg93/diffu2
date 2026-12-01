"""A crop as an engine that is not ours is asked to draw it: what the crop pipeline's first steps (``CropPromptStep``,
``ReferenceGridStep`` and MOSS-Image's ``MossLayoutPromptStep``) feed the model, computed by the same functions with no
model loaded. An SGLang Diffusion server with the ``diffu_sglang_moss`` plugin draws the page our pipeline draws when it
is sent this prompt, this sample, this size and the same noise seed on a CPU generator."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from PIL import Image
from pydantic import BaseModel, ConfigDict

from diffu_core.repo import ModelIndex
from diffu_moss.sample_caption import sample_layout_prompt
from diffu_moss.train.pairs import SampleSize
from diffu_page.draw.blocks.crop import SAMPLE_SIZE
from diffu_page.draw.plan import CropPlan
from diffu_page.draw.sample import sized_sample
from diffu_page.page.crops.geometry import LayoutBox


class PageRequest(BaseModel):
    """What a model is given to draw one crop: MOSS's Layout prompt, the sample image sized as the model was trained
    to read it (none without a reference), and the size in pixels to draw at."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    prompt: str
    sample: Image.Image | None
    width: int
    height: int


def model_sample_size(model: Path) -> SampleSize:
    """The rule the MOSS-Image model directory ``model`` sizes its samples by: its model index's ``sample_size``,
    ``half`` when the index names none (as ``ReferenceGridStep`` reads it).

    Raises:
        ValueError: If the directory holds no model index, or its index names a rule no :class:`SampleSize` knows.
    """
    named = (ModelIndex.read(model).model_extra or {}).get(SAMPLE_SIZE.name, SAMPLE_SIZE.default)
    try:
        return SampleSize(named)
    except ValueError as error:
        raise ValueError(f"the model sizes its samples by {named!r}, which no rule here knows") from error


def page_request(
    plan: CropPlan,
    reference: Image.Image | None,
    *,
    sample_size: SampleSize,
    reference_lines: Sequence[LayoutBox] = (),
) -> PageRequest:
    """What the crop pipeline's first steps feed the model for ``plan``, for an engine that is not ours: the plan's
    caption and lines compiled as MOSS's Layout prompt (:func:`diffu_moss.sample_caption.sample_layout_prompt`, its
    citations naming the sample image when there is a ``reference``), the reference sized by ``sample_size``
    (:func:`diffu_page.draw.sample.sized_sample`, cut by ``reference_lines`` when the rule needs them) and the plan's
    size. Nothing is loaded.

    Raises:
        ValueError: If the caption has no layout list or a line's row does not quote its text, or the rule is legible,
            the plan a window, and the reference comes without its line boxes.
    """
    sample = None
    if reference is not None:
        sample = sized_sample(reference, sample_size, plan=plan, lines=list(reference_lines))
    texts = {line.id: line.text for line in plan.lines}
    prompt = sample_layout_prompt(plan.caption, texts, (plan.width, plan.height), sample=sample is not None)
    return PageRequest(prompt=prompt, sample=sample, width=plan.width, height=plan.height)
