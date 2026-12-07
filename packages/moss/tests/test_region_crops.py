"""A cache of region crops (diffu_moss.train.region_crops) on conftest's tiny pairs: each entry a manifest names keeps
its first cache's target latents and prompt embeddings and gains its crops encoded by the VAE, whole or in shards; a
training reads the crops at their offsets in place of the sample, records their place in its checkpoints' config, and
refuses a cache that gives its references otherwise than it is told. The crops encoded with their paper taken out
(``ink_crops``), and each prompt bound in words to its crops and encoded anew (``bind_prompt``)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from diffu_moss.latents import decode_latents, encode_latents, image_pixels
from diffu_moss.paper import ink_only, paper_only
from diffu_moss.sample_caption import CROP_ROW, crop_bound_prompt
from diffu_moss.train.cache import CACHE_DTYPE, ENTRIES, encoder_pipeline, load_sample, read_entries, read_record
from diffu_moss.train.full import FullSettings
from diffu_moss.train.loop import TrainSettings, flow_matching_loss, train
from diffu_moss.train.records import CACHE_RECORD
from diffu_moss.train.region_crops import (
    CROP_IMAGES,
    REGION_CROP_BUILD,
    REGION_CROPS,
    RegionCropBuild,
    RegionCropCacheSettings,
    RegionCropFile,
    RegionCropRow,
    crop_box,
    read_region_crops,
    write_region_crop_cache,
)
from diffu_moss.transformer import MossTransformer

CROPS = (((32, 16), (-0.5, 1.0)), ((16, 32), (0.0, -1.5)))  # each entry's two crops: (width, height) px, offset


def _noise(size: tuple[int, int], seed: int) -> Image.Image:
    pixels = torch.rand(size[1], size[0], 3, generator=torch.Generator().manual_seed(seed))
    return Image.fromarray((pixels * 255).to(torch.uint8).numpy())


@pytest.fixture(scope="module")
def crop_manifest(tiny_pair_cache: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A manifest of region crops for the tiny pairs' cache, as ``diffu_page.data.region_crop_pairs`` writes one: each
    entry drawn with its sample given two noise crops (:data:`CROPS`), the rest left out."""
    out = tmp_path_factory.mktemp("crop_manifest")
    (out / CROP_IMAGES).mkdir()
    entries = read_entries(tiny_pair_cache)
    rows = []
    for k, entry in enumerate(entry for entry in entries if entry.variant.takes_reference):
        crops = []
        for index, (size, offset) in enumerate(CROPS):
            name = f"{CROP_IMAGES}/{k}_{index}.png"
            _noise(size, 10 * k + index).save(out / name)
            crops.append(RegionCropFile(file=name, source=f"s{index}", target=f"t{index}", size=size, offset=offset))
        rows.append(RegionCropRow(entry=entry.file, pair=entry.pair, crops=crops))
    (out / REGION_CROPS).write_text("".join(f"{row.model_dump_json()}\n" for row in rows), encoding="utf-8")
    RegionCropBuild(
        cache=str(tiny_pair_cache),
        pairs=read_record(tiny_pair_cache).pairs,
        place="over",
        max_width=512,
        max_height=512,
        seed=0,
        entries_read=len(entries),
        served=len(rows),
        skipped={"no sample": len(entries) - len(rows)},
    ).write(out / REGION_CROP_BUILD)
    return out / REGION_CROPS


@pytest.fixture(scope="module")
def crop_cache(tiny_pair_cache: Path, crop_manifest: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The tiny pairs' cache with its region crops, in one run."""
    out = tmp_path_factory.mktemp("crop_cache") / "cache"
    write_region_crop_cache(tiny_pair_cache, crop_manifest, out, RegionCropCacheSettings(device="cpu"))
    return out


def test_region_crop_cache_holds_each_entry_s_crops_encoded_beside_its_first_cache_s_target_and_prompt(
    tiny_moss: Path, tiny_pair_cache: Path, crop_manifest: Path, crop_cache: Path
) -> None:
    vae = encoder_pipeline(tiny_moss, "cpu", ("vae",)).vae
    rows = read_region_crops(crop_manifest)
    firsts = {entry.file: entry for entry in read_entries(tiny_pair_cache)}

    entries = read_entries(crop_cache)

    assert [entry.file for entry in entries] == [row.entry for row in rows]
    assert read_record(crop_cache).region_crops is not None
    for entry, row in zip(entries, rows, strict=True):
        cached, first = load_sample(crop_cache, entry, "cpu"), load_sample(tiny_pair_cache, firsts[entry.file], "cpu")
        assert cached.reference is None and entry.reference_size is None
        assert torch.equal(cached.target, first.target) and torch.equal(cached.prompt_embeds, first.prompt_embeds)
        assert [(crop.size, crop.offset) for crop in entry.region_crops or ()] == list(CROPS)
        for latents, crop in zip(cached.region_crops, row.crops, strict=True):
            with Image.open(crop_manifest.parent / crop.file) as image:
                expected = encode_latents(vae, image_pixels(image)).to(CACHE_DTYPE)
            assert torch.equal(latents, expected)


def test_region_crop_cache_in_shards_then_finished_is_the_cache_one_run_writes(
    tiny_pair_cache: Path, crop_manifest: Path, crop_cache: Path, tmp_path: Path
) -> None:
    out = tmp_path / "cache"
    for shard in range(2):
        write_region_crop_cache(
            tiny_pair_cache, crop_manifest, out, RegionCropCacheSettings(device="cpu", shard=shard, shards=2)
        )
    unfinished = sorted(path.name for path in out.iterdir())

    record = write_region_crop_cache(tiny_pair_cache, crop_manifest, out, RegionCropCacheSettings(device="cpu"))

    assert ENTRIES not in unfinished and CACHE_RECORD not in unfinished
    assert (out / ENTRIES).read_text() == (crop_cache / ENTRIES).read_text()
    assert record == read_record(crop_cache)
    for entry in read_entries(out):
        ours, one_run = load_sample(out, entry, "cpu"), load_sample(crop_cache, entry, "cpu")
        assert all(torch.equal(a, b) for a, b in zip(ours.region_crops, one_run.region_crops, strict=True))


@pytest.fixture(scope="module")
def kept_cache(tiny_pair_cache: Path, crop_manifest: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The tiny pairs' cache with its region crops beside each entry's whole sample."""
    out = tmp_path_factory.mktemp("kept_cache") / "cache"
    write_region_crop_cache(
        tiny_pair_cache, crop_manifest, out, RegionCropCacheSettings(device="cpu", keep_sample=True)
    )
    return out


def test_region_crop_cache_keeping_the_sample_holds_it_as_the_first_cache_did_beside_the_same_crops(
    tiny_pair_cache: Path, crop_cache: Path, kept_cache: Path
) -> None:
    firsts = {entry.file: entry for entry in read_entries(tiny_pair_cache)}
    crops_only = {entry.file: entry for entry in read_entries(crop_cache)}

    entries = read_entries(kept_cache)

    origin = read_record(kept_cache).region_crops
    assert origin is not None and origin.sample_kept
    for entry in entries:
        kept, first = load_sample(kept_cache, entry, "cpu"), load_sample(tiny_pair_cache, firsts[entry.file], "cpu")
        lone = load_sample(crop_cache, crops_only[entry.file], "cpu")
        assert first.reference is not None and kept.reference is not None
        assert torch.equal(kept.reference, first.reference)
        assert entry.reference_size == firsts[entry.file].reference_size
        assert entry.region_crops == crops_only[entry.file].region_crops
        assert all(torch.equal(a, b) for a, b in zip(kept.region_crops, lone.region_crops, strict=True))


def test_region_crop_cache_with_a_paper_sample_holds_the_kept_sample_with_its_writing_taken_out(
    tiny_moss: Path, tiny_pair_cache: Path, crop_manifest: Path, kept_cache: Path, tmp_path: Path
) -> None:
    vae = encoder_pipeline(tiny_moss, "cpu", ("vae",)).vae
    out = tmp_path / "cache"

    record = write_region_crop_cache(
        tiny_pair_cache,
        crop_manifest,
        out,
        RegionCropCacheSettings(device="cpu", keep_sample=True, paper_sample=True),
    )

    assert record is not None and record.region_crops is not None and record.region_crops.sample_paper_only
    kept = {entry.file: entry for entry in read_entries(kept_cache)}
    for entry in read_entries(out):
        whole = load_sample(kept_cache, kept[entry.file], "cpu").reference
        paper = load_sample(out, entry, "cpu").reference
        assert whole is not None and paper is not None and entry.reference_size == kept[entry.file].reference_size
        expected = encode_latents(vae, paper_only(decode_latents(vae, whole))).to(CACHE_DTYPE)
        assert torch.equal(paper, expected) and not torch.equal(paper, whole)


def test_a_paper_sample_is_refused_without_the_kept_sample() -> None:
    with pytest.raises(ValueError, match="--paper-sample needs --keep-sample"):
        RegionCropCacheSettings(device="cpu", paper_sample=True)


def test_region_crop_cache_with_ink_crops_holds_each_crop_with_its_paper_taken_out(
    tiny_moss: Path, tiny_pair_cache: Path, crop_manifest: Path, crop_cache: Path, tmp_path: Path
) -> None:
    vae = encoder_pipeline(tiny_moss, "cpu", ("vae",)).vae
    out = tmp_path / "cache"

    record = write_region_crop_cache(
        tiny_pair_cache, crop_manifest, out, RegionCropCacheSettings(device="cpu", ink_crops=True)
    )

    assert record is not None and record.region_crops is not None and record.region_crops.crops_ink_only
    as_cut = {entry.file: entry for entry in read_entries(crop_cache)}
    for entry, row in zip(read_entries(out), read_region_crops(crop_manifest), strict=True):
        inked, whole = load_sample(out, entry, "cpu"), load_sample(crop_cache, as_cut[entry.file], "cpu")
        assert torch.equal(inked.prompt_embeds, whole.prompt_embeds) and entry.prompt == as_cut[entry.file].prompt
        for latents, cut, crop in zip(inked.region_crops, whole.region_crops, row.crops, strict=True):
            with Image.open(crop_manifest.parent / crop.file) as image:
                expected = encode_latents(vae, ink_only(image_pixels(image))).to(CACHE_DTYPE)
            assert torch.equal(latents, expected) and not torch.equal(latents, cut)


def test_region_crop_cache_with_bound_prompts_names_the_crops_in_each_prompt_and_encodes_it_anew(
    tiny_moss: Path, tiny_pair_cache: Path, crop_manifest: Path, crop_cache: Path, tmp_path: Path
) -> None:
    encoders = encoder_pipeline(tiny_moss, "cpu", ("text_encoder", "tokenizer"))
    out = tmp_path / "cache"

    record = write_region_crop_cache(
        tiny_pair_cache, crop_manifest, out, RegionCropCacheSettings(device="cpu", bind_prompt=True)
    )

    entries = read_entries(out)
    assert record is not None and record.region_crops is not None
    assert record.region_crops.prompts_bound == len(entries) > 0
    unbound = {entry.file: entry for entry in read_entries(crop_cache)}
    for entry, row in zip(entries, read_region_crops(crop_manifest), strict=True):
        first = unbound[entry.file]
        assert entry.prompt == crop_bound_prompt(first.prompt, [crop_box(crop) for crop in row.crops])
        bound, as_cached = load_sample(out, entry, "cpu"), load_sample(crop_cache, first, "cpu")
        expected = encoders(prompt=entry.prompt, output="prompt_embeds").to(CACHE_DTYPE)
        assert torch.equal(bound.prompt_embeds, expected) and entry.tokens == expected.shape[1] > first.tokens
        assert all(torch.equal(a, b) for a, b in zip(bound.region_crops, as_cached.region_crops, strict=True))


def test_crop_bound_prompt_names_the_handwriting_sample_over_each_line_and_adds_a_row_for_each_crop() -> None:
    line = {"label": "text", "caption": "Handwritten line, cursive script in the sample image's hand and ink."}
    paper = {"label": "object", "caption": "The paper of the sample image.", "bbox": [-16, -32, 16, 32]}
    summary = {"caption": "Create a scan of a new handwritten page in the hand, ink and paper of the sample image."}
    prompt = json.dumps({"summary": summary, "items": [paper, line | {"text": "Anno", "bbox": [-8, -24, 0, 24]}]})

    bound = json.loads(crop_bound_prompt(prompt, [(-8, -24, 8, 8)]))

    assert bound["summary"]["caption"] == (
        "Create a scan of a new handwritten page on the paper of the sample image, each block of lines in the hand "
        "and ink of the handwriting sample laid over it."
    )
    assert bound["items"][0] == paper  # the paper is the sample image's still
    assert bound["items"][1] == {
        "label": "text",
        "caption": "Handwritten line, cursive script in the hand and ink of the handwriting sample laid over its block.",
        "text": "Anno",
        "bbox": [-8, -24, 0, 24],
    }
    assert bound["items"][2] == {"label": "object", "caption": CROP_ROW, "bbox": [-8, -24, 8, 8]}


def test_crop_bound_prompt_refuses_a_prompt_that_names_no_sample_image_s_hand() -> None:
    generic = json.dumps({"summary": {"caption": "A handwritten page."}, "items": []})

    with pytest.raises(ValueError, match="names no sample image's hand"):
        crop_bound_prompt(generic, [(0, 0, 16, 16)])


def test_crop_box_is_the_crop_s_place_on_its_target_in_the_prompt_s_coordinates() -> None:
    crop = RegionCropFile(file="crops/0_0.png", source="s", target="t", size=(32, 16), offset=(-0.5, 1.0))

    assert crop_box(crop) == (-16, 0, 0, 32)  # 16 px tall, its centre half a row above the canvas's; 32 px wide


def test_flow_matching_loss_reads_a_kept_sample_beside_the_region_crops(tiny_moss_dit: Path, kept_cache: Path) -> None:
    dit = MossTransformer.from_pretrained(str(tiny_moss_dit), torch_dtype=torch.float32).eval()
    sample = load_sample(kept_cache, read_entries(kept_cache)[0], "cpu")
    noise = torch.randn(sample.target.shape, generator=torch.Generator().manual_seed(0))

    with torch.no_grad():
        with_sample, crops_alone = (
            flow_matching_loss(dit, drawn, 0.5, noise).item()
            for drawn in (sample, sample.model_copy(update={"reference": None}))
        )

    assert with_sample != crops_alone


def test_flow_matching_loss_reads_an_entry_s_region_crops_each_at_its_offset(
    tiny_moss_dit: Path, crop_cache: Path
) -> None:
    dit = MossTransformer.from_pretrained(str(tiny_moss_dit), torch_dtype=torch.float32).eval()
    sample = load_sample(crop_cache, read_entries(crop_cache)[0], "cpu")
    entry = sample.entry
    moved = [crop.model_copy(update={"offset": (0.0, 0.0)}) for crop in entry.region_crops or ()]
    noise = torch.randn(sample.target.shape, generator=torch.Generator().manual_seed(0))

    with torch.no_grad():
        losses = [
            flow_matching_loss(dit, drawn, 0.5, noise).item()
            for drawn in (
                sample,
                sample.model_copy(update={"region_crops": []}),
                sample.model_copy(update={"entry": entry.model_copy(update={"region_crops": moved})}),
            )
        ]

    assert losses[0] != losses[1]  # the crops are read
    assert losses[0] != losses[2]  # at their offsets


def test_a_full_fine_tune_on_region_crops_records_their_place_in_its_checkpoints_config(
    tiny_moss_dit: Path, crop_cache: Path, tmp_path: Path
) -> None:
    settings = TrainSettings(steps=1, full=FullSettings(), region_crops="over", device="cpu")

    checkpoint = train(tiny_moss_dit, crop_cache, tmp_path / "run", settings)

    assert MossTransformer.from_pretrained(str(checkpoint / "transformer")).config.region_crops == "over"


def test_a_full_fine_tune_on_region_crops_reads_them_all_at_reference_index_1_and_records_it(
    tiny_moss_dit: Path, crop_cache: Path, tmp_path: Path
) -> None:
    settings = TrainSettings(steps=1, full=FullSettings(learning_rate=0.0), region_crops="over", device="cpu")
    sample = load_sample(crop_cache, read_entries(crop_cache)[0], "cpu")
    noise = torch.randn(sample.target.shape, generator=torch.Generator().manual_seed(0))
    base = MossTransformer.from_pretrained(str(tiny_moss_dit), torch_dtype=torch.float32).eval()

    checkpoint = train(tiny_moss_dit, crop_cache, tmp_path / "run", settings)

    trained = MossTransformer.from_pretrained(str(checkpoint / "transformer"), torch_dtype=torch.float32).eval()
    assert (base.config.region_crop_index, trained.config.region_crop_index) == ("own", "shared")
    with torch.no_grad():  # the weights unmoved (a learning rate of 0): the index alone changes what the crops give
        assert (
            flow_matching_loss(trained, sample, 0.5, noise).item()
            != flow_matching_loss(base, sample, 0.5, noise).item()
        )


@pytest.mark.parametrize(
    ("given", "refusal"),
    [
        pytest.param(None, "gives region crops: --region-crops over", id="crops-without-the-option"),
        pytest.param("beside", "gives region crops: --region-crops over", id="crops-at-another-place"),
    ],
)
def test_training_refuses_a_region_crop_cache_given_otherwise(
    crop_cache: Path, tmp_path: Path, given: str | None, refusal: str
) -> None:
    (tmp_path / "no_dit").mkdir()  # refused before the DiT is loaded
    settings = TrainSettings.model_validate(
        {"steps": 1, "full": FullSettings(), "region_crops": given, "device": "cpu"}
    )

    with pytest.raises(ValueError, match=refusal):
        train(tmp_path / "no_dit", crop_cache, tmp_path / "run", settings)


def test_training_refuses_region_crops_on_a_cache_of_whole_samples(tiny_pair_cache: Path, tmp_path: Path) -> None:
    (tmp_path / "no_dit").mkdir()
    settings = TrainSettings(steps=1, full=FullSettings(), region_crops="over", device="cpu")

    with pytest.raises(ValueError, match="gives whole samples: train it without --region-crops"):
        train(tmp_path / "no_dit", tiny_pair_cache, tmp_path / "run", settings)
