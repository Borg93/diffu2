"""A crop as an engine that is not ours is asked to draw it (diffu_page.draw.request): the prompt, sample and size that
page_request computes with no model loaded are exactly what the crop pipeline's first steps feed a MOSS-Image model
(conftest's tiny MOSS, on the CPU) when it draws the same plan, with a sample sized by either rule its index may name
and without one; and the rule is read from the model directory's index as the pipeline reads it."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest
from PIL import Image

from diffu_core.repo import INDEX
from diffu_moss.modular_pipelines.moss import encoders
from diffu_moss.train.pairs import SampleSize
from diffu_page.captions.prompt import LineRecord, PageStyle
from diffu_page.captions.restyle import ReferenceCaption
from diffu_page.draw.blocks import crop
from diffu_page.draw.pipeline import DrawSettings, crop_blocks, draw_crop, load_pipeline
from diffu_page.draw.plan import CropPlan, Reference, plan_whole_page
from diffu_page.draw.request import model_sample_size, page_request
from diffu_page.page.layout import load_xml_layout
from diffu_page.quality.judge import LineVerdict

SETTINGS = DrawSettings(steps=2, device="cpu")


def _reads_right(image: Image.Image, lines: Sequence[LineRecord]) -> list[LineVerdict]:
    """A judge that reads every line's text right."""
    return [LineVerdict.of(line.text, line.text) for line in lines]


def _naming(repo: Path, out: Path, sample_size: str) -> Path:
    """``out``: the MOSS repo ``repo``'s model index (its components where they are), naming ``sample_size``."""
    index = json.loads((repo / INDEX).read_text(encoding="utf-8"))
    out.mkdir(parents=True)
    (out / INDEX).write_text(json.dumps({**index, "sample_size": sample_size}), encoding="utf-8")
    return out


@pytest.fixture(scope="module")
def legible_moss(tiny_moss_reference: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The tiny MOSS that takes a reference image, its index naming the legible rule."""
    return _naming(tiny_moss_reference, tmp_path_factory.mktemp("legible") / "moss", "legible")


@pytest.fixture
def sample_path(tmp_path: Path) -> Path:
    """A 480 x 640 px sample page (a gradient), as a page job names its reference."""
    path = tmp_path / "sample.png"
    Image.linear_gradient("L").resize((480, 640)).convert("RGB").save(path)
    return path


@pytest.fixture
def referenced_plan(body_and_notes_page: Path, page_style: PageStyle, sample_path: Path) -> CropPlan:
    """The body-and-notes page planned whole at 64 x 80 px, captioned for a sample (its citations name it)."""
    reference = Reference(image=sample_path, caption=ReferenceCaption.SAMPLE)
    return plan_whole_page(load_xml_layout(body_and_notes_page), page_style, pixels=64 * 80, reference=reference)


class Recorded:
    """What the crop pipeline's steps computed while it drew: the Layout prompts and the sized samples."""

    def __init__(self) -> None:
        self.prompts: list[str] = []
        self.samples: list[Image.Image] = []


@pytest.fixture
def recorded(monkeypatch: pytest.MonkeyPatch) -> Recorded:
    """The crop pipeline's ``sample_layout_prompt`` and ``sized_sample`` wrapped where its steps look them up, each
    result recorded."""
    seen = Recorded()

    def recording[**P, R](function: Callable[P, R], into: list[R]) -> Callable[P, R]:
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            result = function(*args, **kwargs)
            into.append(result)
            return result

        return wrapper

    monkeypatch.setattr(encoders, "sample_layout_prompt", recording(encoders.sample_layout_prompt, seen.prompts))
    monkeypatch.setattr(crop, "sized_sample", recording(crop.sized_sample, seen.samples))
    return seen


@pytest.mark.parametrize(
    ("repo", "rule"),
    [
        pytest.param("tiny_moss_reference", SampleSize.HALF, id="shrunk-for-a-model-whose-index-names-none"),
        pytest.param("legible_moss", SampleSize.LEGIBLE, id="legible-at-the-pages-pixel-count"),
    ],
)
def test_page_request_is_the_prompt_sample_and_size_the_crop_pipeline_feeds_the_model_for_a_page_with_a_sample(
    repo: str,
    rule: SampleSize,
    referenced_plan: CropPlan,
    sample_path: Path,
    recorded: Recorded,
    request: pytest.FixtureRequest,
) -> None:
    model = request.getfixturevalue(repo)
    pipe = load_pipeline(model, crop_blocks, loras={}, settings=SETTINGS)
    reference = Image.open(sample_path)
    drawn = draw_crop(
        pipe, referenced_plan, name="p", seed=0, reference=reference, settings=SETTINGS, judge=_reads_right
    )

    asked = page_request(referenced_plan, reference, sample_size=model_sample_size(model))

    [prompt], [sample] = recorded.prompts, recorded.samples
    assert model_sample_size(model) is rule
    assert asked.prompt == prompt
    assert "the sample image" in asked.prompt
    assert asked.sample is not None
    assert (asked.sample.size, asked.sample.tobytes()) == (sample.size, sample.tobytes())
    assert (asked.width, asked.height) == (referenced_plan.width, referenced_plan.height) == drawn.image.size


def test_page_request_without_a_reference_drops_the_captions_citations_and_sends_no_sample_as_the_pipeline_does(
    tiny_moss: Path, referenced_plan: CropPlan, recorded: Recorded
) -> None:
    pipe = load_pipeline(tiny_moss, crop_blocks, loras={}, settings=SETTINGS)
    draw_crop(pipe, referenced_plan, name="p", seed=0, reference=None, settings=SETTINGS, judge=_reads_right)

    asked = page_request(referenced_plan, None, sample_size=model_sample_size(tiny_moss))

    assert (recorded.prompts, recorded.samples) == ([asked.prompt], [])
    assert "<ref_image_0>" not in asked.prompt
    assert "the sample image" not in asked.prompt
    assert asked.sample is None
    assert (asked.width, asked.height) == (referenced_plan.width, referenced_plan.height)


def test_model_sample_size_refuses_a_rule_no_sample_size_knows(tiny_moss_reference: Path, tmp_path: Path) -> None:
    repo = _naming(tiny_moss_reference, tmp_path / "moss", "quarter")

    with pytest.raises(ValueError, match="sizes its samples by 'quarter', which no rule here knows"):
        model_sample_size(repo)
