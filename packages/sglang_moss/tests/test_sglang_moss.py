"""SGLang Diffusion with diffu_sglang_moss draws, on CPU, bit for bit the image our own pipeline draws from the same
model, prompt and noise, with a sample page (over the page, or above it for a DiT trained so) and without one, at
both pipelines' default guidance; and a model whose DiT takes no reference is refused one. The joint block hands
SGLang's fused helpers each part of the tokens with one modulation row a sample; with our guidance stop SGLang draws
what our pipeline draws with it. The DiT's projection precision (``DIFFU_SGLANG_DIT_PRECISION``): at ``bf16`` the
image is the same bit for bit; in MXFP8 every joint-block projection is swapped and SGLang draws what our pipeline
draws with its own MXFP8; an unknown precision is refused.

SGLang runs in its own environment (packages/sglang_moss/README.md): ``DIFFU_SGLANG_PYTHON`` names its interpreter,
which runs ``sglang_draw.py`` with this checkout's plugin first on its path. Without it these tests skip.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
from diffusers.guiders import ClassifierFreeGuidance
from PIL import Image

from diffu_moss.export_hf import export_hf
from diffu_moss.modular_pipelines.moss import MossModularPipeline
from diffu_moss.modular_pipelines.moss.denoise import GUIDANCE_SCALE
from diffu_moss.mxfp8 import DIT_LINEARS, quantize_linears

SGLANG_PYTHON = os.environ.get("DIFFU_SGLANG_PYTHON")
pytestmark = pytest.mark.skipif(
    SGLANG_PYTHON is None, reason="DIFFU_SGLANG_PYTHON names no SGLang environment (packages/sglang_moss/README.md)"
)
DRAW = Path(__file__).parent / "sglang_draw.py"
PLUGIN = Path(__file__).parents[1] / "src"
PROMPT = "a page of handwriting"
SIZE, STEPS, SEED = 64, 3, 7
SAMPLE_SIZE = (48, 32)  # px: a 3 x 2 latent grid, not the drawn image's 4 x 4
UNCOND_SKIP_LAYERS = [1]  # the tiny model's (its index's); the plugin's other guidance defaults are ours


def _sample(path: Path) -> Path:
    pixels = np.random.default_rng(3).integers(0, 256, (SAMPLE_SIZE[1], SAMPLE_SIZE[0], 3), dtype=np.uint8)
    Image.fromarray(pixels).save(path)
    return path


def _ours(model: Path, sample: Path | None, guidance_stop: float = 1.0, mxfp8: bool = False) -> np.ndarray:
    """Our pipeline's image ``[3, H, W]`` in [0, 1]: the VAE in float32, the rest in bfloat16, as the page pipeline
    loads it and as SGLang's MOSS-Image config does; guided until ``guidance_stop`` of the steps, as the page
    pipeline's guider is (its ``stop``); with ``mxfp8`` the DiT's joint-block projections in MXFP8, as
    ``MossInference(precision="mxfp8")`` sets them."""
    pipe = MossModularPipeline.from_pretrained(str(model))
    pipe.load_components(dtype={"vae": torch.float32, "default": torch.bfloat16})
    if mxfp8:
        quantize_linears(pipe.transformer, DIT_LINEARS)
    if guidance_stop != 1.0:
        pipe.update_components(guider=ClassifierFreeGuidance(guidance_scale=GUIDANCE_SCALE, stop=guidance_stop))
    images = pipe(
        prompt=PROMPT,
        height=SIZE,
        width=SIZE,
        num_inference_steps=STEPS,
        generator=torch.Generator("cpu").manual_seed(SEED),
        output_type="pt",
        output="images",
        **({} if sample is None else {"image": Image.open(sample)}),
    )
    return images[0].float().numpy()


def _sglang(
    model: Path,
    sample: Path | None,
    work: Path,
    extra: dict[str, object] | None = None,
    env_extra: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """SGLang drawing from ``model`` on CPU, its image saved to ``work / "sglang.npy"``; ``extra`` more sampling
    parameters; ``env_extra`` set in SGLang's environment, which loads the test extension (``sglang_test_ext``, the
    plugin and what a test asks of it) when it names its switches (``DIFFU_TEST_*``)."""
    params: dict[str, object] = {"prompt": PROMPT, "height": SIZE, "width": SIZE, "num_inference_steps": STEPS}
    params |= {"seed": SEED, "generator_device": "cpu", "uncond_skip_layers": UNCOND_SKIP_LAYERS}
    if sample is not None:
        params["image_path"] = str(sample)
    params |= extra or {}
    server = {"num_gpus": 1, "attention_backend": "torch_sdpa", "disable_autocast": True}
    request = work / "request.json"
    request.write_text(json.dumps({"model": str(model), "params": params, "server": server}), encoding="utf-8")
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "SGLANG_DIFFUSION_PLATFORM_OVERRIDE": "cpu",
        "SGLANG_EXTERNAL_MODEL_PACKAGE": (
            "sglang_test_ext" if any(key.startswith("DIFFU_TEST_") for key in env_extra or {}) else "diffu_sglang_moss"
        ),
        "PYTHONPATH": os.pathsep.join((str(PLUGIN), str(Path(__file__).parent))),
        "HF_HUB_OFFLINE": "1",
        **(env_extra or {}),
    }
    command = [str(SGLANG_PYTHON), str(DRAW), str(request), str(work / "sglang.npy")]
    return subprocess.run(command, env=env, cwd=work, capture_output=True, text=True, timeout=900, check=False)


@pytest.mark.parametrize("with_sample", [False, True], ids=["text-only", "sample-page"])
def test_sglang_draws_bit_for_bit_what_our_pipeline_draws(
    tiny_moss_reference: Path, tmp_path: Path, with_sample: bool
) -> None:
    export_hf(tiny_moss_reference, tmp_path / "hf")
    sample = _sample(tmp_path / "sample.png") if with_sample else None
    ours = _ours(tiny_moss_reference, sample)

    drawn = _sglang(tmp_path / "hf", sample, tmp_path)

    assert drawn.returncode == 0, drawn.stdout[-4000:] + drawn.stderr[-4000:]
    np.testing.assert_array_equal(np.load(tmp_path / "sglang.npy"), ours)


def test_sglang_lays_the_sample_above_the_page_for_a_dit_trained_so(
    tiny_moss_reference_above: Path, tmp_path: Path
) -> None:
    export_hf(tiny_moss_reference_above, tmp_path / "hf")
    sample = _sample(tmp_path / "sample.png")
    ours = _ours(tiny_moss_reference_above, sample)

    drawn = _sglang(tmp_path / "hf", sample, tmp_path)

    assert drawn.returncode == 0, drawn.stdout[-4000:] + drawn.stderr[-4000:]
    np.testing.assert_array_equal(np.load(tmp_path / "sglang.npy"), ours)


def test_sglang_refuses_a_sample_to_a_model_whose_dit_takes_none(tiny_moss: Path, tmp_path: Path) -> None:
    export_hf(tiny_moss, tmp_path / "hf")

    drawn = _sglang(tmp_path / "hf", _sample(tmp_path / "sample.png"), tmp_path)

    assert drawn.returncode != 0
    assert "this MOSS-Image model takes no reference image" in drawn.stdout + drawn.stderr


GUIDANCE_STOP = 0.5  # of 3 steps: the first guided, the last two the conditional pass alone


def test_sglang_stops_guidance_where_our_pipeline_does(tiny_moss_reference_above: Path, tmp_path: Path) -> None:
    export_hf(tiny_moss_reference_above, tmp_path / "hf")
    sample = _sample(tmp_path / "sample.png")
    ours = _ours(tiny_moss_reference_above, sample, guidance_stop=GUIDANCE_STOP)
    assert not np.array_equal(ours, _ours(tiny_moss_reference_above, sample))  # the stop changes the page

    drawn = _sglang(tmp_path / "hf", sample, tmp_path, extra={"guidance_stop": GUIDANCE_STOP})

    assert drawn.returncode == 0, drawn.stdout[-4000:] + drawn.stderr[-4000:]
    np.testing.assert_array_equal(np.load(tmp_path / "sglang.npy"), ours)


def _recorded(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_the_joint_block_hands_sglangs_fused_helpers_one_modulation_row_a_part(
    tiny_moss_reference_above: Path, tmp_path: Path
) -> None:
    export_hf(tiny_moss_reference_above, tmp_path / "hf")
    sample = _sample(tmp_path / "sample.png")
    record = tmp_path / "calls.jsonl"

    drawn = _sglang(tmp_path / "hf", sample, tmp_path, env_extra={"DIFFU_TEST_RECORD": str(record)})

    assert drawn.returncode == 0, drawn.stdout[-4000:] + drawn.stderr[-4000:]
    calls = _recorded(record)
    reference_tokens = (SAMPLE_SIZE[0] // 16) * (SAMPLE_SIZE[1] // 16)
    for helper, rows in (("_norm_modulate", [[1, 32], [1, 32]]), ("residual_gate_add", [[1, 1, 32]])):
        parts = [call["shapes"] for call in calls if call["helper"] == helper]
        assert parts, f"{helper} was never called"
        assert all(shapes[-len(rows) :] == rows for shapes in parts)  # its scale and shift, or its gate: one row
        assert {shapes[0][1] for shapes in parts[1::2]} == {reference_tokens}  # every second part: the sample's


PRECISION = "DIFFU_SGLANG_DIT_PRECISION"
PROJECTIONS = 6  # a joint block's: q, k, v, o, ffn_up_gate, ffn_down


def _layers(model: Path) -> int:
    return json.loads((model / "transformer" / "config.json").read_text(encoding="utf-8"))["num_layers"]


def test_the_dit_precision_switch_at_bf16_draws_bit_for_bit_as_before(
    tiny_moss_reference_above: Path, tmp_path: Path
) -> None:
    export_hf(tiny_moss_reference_above, tmp_path / "hf")
    sample = _sample(tmp_path / "sample.png")
    ours = _ours(tiny_moss_reference_above, sample)

    drawn = _sglang(tmp_path / "hf", sample, tmp_path, env_extra={PRECISION: "bf16"})

    assert drawn.returncode == 0, drawn.stdout[-4000:] + drawn.stderr[-4000:]
    assert "layers swapped" not in drawn.stdout + drawn.stderr
    np.testing.assert_array_equal(np.load(tmp_path / "sglang.npy"), ours)


def _swapped(record: Path, layer_class: str) -> int:
    """How many distinct quantized projections of ``layer_class`` ran."""
    return len({call["layer"] for call in _recorded(record) if call["helper"] == layer_class})


@pytest.mark.parametrize("with_sample", [False, True], ids=["text-only", "sample-page"])
def test_an_mxfp8_dit_draws_what_our_pipelines_mxfp8_draws(
    tiny_moss_reference_above: Path, tmp_path: Path, with_sample: bool
) -> None:
    export_hf(tiny_moss_reference_above, tmp_path / "hf")
    sample = _sample(tmp_path / "sample.png") if with_sample else None
    ours = _ours(tiny_moss_reference_above, sample, mxfp8=True)
    assert not np.array_equal(ours, _ours(tiny_moss_reference_above, sample))  # MXFP8 changes the page
    record = tmp_path / "calls.jsonl"

    drawn = _sglang(tmp_path / "hf", sample, tmp_path, env_extra={PRECISION: "mxfp8", "DIFFU_TEST_RECORD": str(record)})

    assert drawn.returncode == 0, drawn.stdout[-4000:] + drawn.stderr[-4000:]
    layers = PROJECTIONS * _layers(tmp_path / "hf")
    assert f"DiT projections in mxfp8: {layers} layers swapped" in drawn.stdout + drawn.stderr
    assert _swapped(record, "MXFP8Linear") == layers
    # the plugin's MXFP8 is diffu_moss.mxfp8's conversion and CPU emulation, the same operands summed in the same
    # order: the same page bit for bit
    np.testing.assert_array_equal(np.load(tmp_path / "sglang.npy"), ours)


def test_an_unknown_precision_is_refused(tiny_moss_reference_above: Path, tmp_path: Path) -> None:
    export_hf(tiny_moss_reference_above, tmp_path / "hf")

    drawn = _sglang(tmp_path / "hf", _sample(tmp_path / "sample.png"), tmp_path, env_extra={PRECISION: "int4"})

    assert drawn.returncode != 0
    assert "DIFFU_SGLANG_DIT_PRECISION='int4'" in drawn.stdout + drawn.stderr
