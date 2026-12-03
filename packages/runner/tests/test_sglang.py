"""Pages drawn by an SGLang Diffusion server (engine ``sglang``) in place of our pipeline, the server faked by an
``httpx.MockTransport`` (no network, no GPU): the client's request to ``/v1/images/edits`` field by field, with and
without a sample, and the replies it refuses; a server that is away (no connection, or one dropped while it drew)
waited for and the page sent again, for no longer than the client's patience, while a page the server answered or
ran out of time on is never sent twice; a draw actor that draws with the server, judges and labels each page and
never loads our pipeline, and keeps a page the server refused with its error; and the settings and runs the server
cannot draw refused before anything is drawn."""

from __future__ import annotations

import base64
import io
import re
from collections.abc import Callable
from email.message import EmailMessage
from email.parser import BytesParser
from email.policy import default
from pathlib import Path
from xml.etree import ElementTree

import httpx
import pytest
from PIL import Image

from diffu_moss.modular_pipelines.moss.denoise import GUIDANCE_SCALE
from diffu_moss.modular_pipelines.moss.encoders import NEGATIVE_PROMPT
from diffu_moss.mxfp8 import Precision
from diffu_moss.train.pairs import SampleSize
from diffu_page.captions.look import ScanLook
from diffu_page.captions.provenance import Provenance
from diffu_page.draw.jobs import CropJob, PageJob, crop_jobs
from diffu_page.draw.pipeline import DrawSettings, Engine, crop_blocks, load_pipeline
from diffu_page.draw.plan import PageStyle
from diffu_page.draw.request import PageRequest, page_request
from diffu_runner.run import RunConfig, RunRefused, check_server
from diffu_runner.sglang import SGLangError, SGLangServer
from diffu_runner.stages import DrawActor, DrawConfig, JudgeModel

URL = "http://sglang.test:30000"
STYLE = PageStyle(
    provenance=Provenance(title="the archive", years="1700"), look=ScanLook(greyscale=False, paper="cream", ink="brown")
)
TEXT = "Anno sextonhundra och tjugo den femte dagen i maj kom for ratten bonden Olof Jonsson ifran Rodon " * 4
SGLANG = DrawSettings(engine=Engine.SGLANG, steps=2, guidance_stop=1.0, device="cpu")

type Handler = Callable[[httpx.Request], httpx.Response]


def _png_reply(size: tuple[int, int]) -> httpx.Response:
    """The server's reply: a drawn page of ``size`` as a base64 PNG."""
    png = io.BytesIO()
    Image.new("RGB", size, (200, 190, 160)).save(png, format="PNG")
    return httpx.Response(200, json={"data": [{"b64_json": base64.b64encode(png.getvalue()).decode()}], "id": "x"})


def _form(request: httpx.Request) -> tuple[dict[str, str], dict[str, tuple[str, str, bytes]]]:
    """A multipart request's fields by name, and its files by name as (file name, content type, bytes)."""
    content_type = request.headers["content-type"]
    assert content_type.startswith("multipart/form-data; boundary=")
    message = BytesParser(policy=default).parsebytes(f"Content-Type: {content_type}\r\n\r\n".encode() + request.content)
    assert isinstance(message, EmailMessage)
    fields: dict[str, str] = {}
    files: dict[str, tuple[str, str, bytes]] = {}
    for part in message.iter_parts():
        name = str(part.get_param("name", header="content-disposition"))
        payload = part.get_payload(decode=True)
        assert isinstance(payload, bytes)
        filename = part.get_filename()
        if filename is None:
            fields[name] = payload.decode()
        else:
            files[name] = (filename, part.get_content_type(), payload)
    return fields, files


def _server(handler: Handler, *, patience: float = 5.0) -> SGLangServer:
    return SGLangServer(URL, patience=patience, transport=httpx.MockTransport(handler))


def _request(sample: Image.Image | None) -> PageRequest:
    return PageRequest(prompt="a page of cursive lines", sample=sample, width=64, height=80)


def test_sglang_server_is_sent_the_pages_prompt_size_seed_and_settings_and_its_sample_as_a_png() -> None:
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return _png_reply((64, 80))

    sample = Image.linear_gradient("L").resize((48, 64)).convert("RGB")

    drawn = _server(handler).draw(_request(sample), seed=7, settings=SGLANG.model_copy(update={"guidance_scale": 2.5}))

    [request] = sent
    fields, files = _form(request)
    assert (request.method, str(request.url)) == ("POST", f"{URL}/v1/images/edits")
    assert fields == {
        "prompt": "a page of cursive lines",
        "size": "64x80",
        "seed": "7",
        "generator_device": "cpu",
        "num_inference_steps": "2",
        "guidance_scale": "2.5",
        "negative_prompt": NEGATIVE_PROMPT,
        "response_format": "b64_json",
        "output_format": "png",
    }
    [(name, (filename, content_type, png))] = files.items()
    assert (name, filename, content_type) == ("image", "sample.png", "image/png")
    assert Image.open(io.BytesIO(png)).tobytes() == sample.tobytes()
    assert (drawn.mode, drawn.size, drawn.getpixel((0, 0))) == ("RGB", (64, 80), (200, 190, 160))


def test_sglang_server_is_sent_no_image_for_a_page_without_a_sample_and_moss_images_own_guidance_when_none() -> None:
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return _png_reply((64, 80))

    _server(handler).draw(_request(None), seed=0, settings=SGLANG.model_copy(update={"guidance_scale": None}))

    fields, files = _form(sent[0])
    assert files == {}
    assert fields["guidance_scale"] == str(GUIDANCE_SCALE)


@pytest.mark.parametrize(
    ("reply", "error"),
    [
        pytest.param(
            httpx.Response(500, text="CUDA out of memory"),
            f"the SGLang server at {URL} answered 500: CUDA out of memory",
            id="an-error",
        ),
        pytest.param(_png_reply((80, 64)), "drew 80x64 px, not the 64x80 px asked for", id="another-size"),
        pytest.param(httpx.Response(200, json={"data": []}), "answered with no PNG image", id="no-image"),
    ],
)
def test_sglang_server_refuses_a_reply_that_is_not_the_page_asked_for(reply: httpx.Response, error: str) -> None:
    server = _server(lambda request: reply)

    with pytest.raises(SGLangError, match=re.escape(error)):
        server.draw(_request(None), seed=0, settings=SGLANG)


AWAY = [
    pytest.param(httpx.ConnectError("Connection refused"), id="refused"),
    pytest.param(httpx.ConnectTimeout("timed out"), id="no-answer-to-the-connection"),
    pytest.param(httpx.ReadError("Connection reset by peer"), id="reset-while-it-drew"),
    pytest.param(httpx.RemoteProtocolError("Server disconnected without sending a response."), id="dropped"),
]


@pytest.fixture
def quick_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    """A server that is away is tried again every 10 ms, not every 5 s."""
    monkeypatch.setattr("diffu_runner.sglang.RETRY_EVERY", 0.01)


@pytest.mark.usefixtures("quick_retries")
@pytest.mark.parametrize("away", AWAY)
def test_sglang_server_waits_for_a_server_that_is_away_and_sends_the_page_again_when_it_is_back(
    away: httpx.TransportError,
) -> None:
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        if len(sent) < 3:
            raise away
        return _png_reply((64, 80))

    drawn = _server(handler).draw(_request(None), seed=7, settings=SGLANG)

    assert drawn.size == (64, 80)
    assert [_form(request)[0]["seed"] for request in sent] == ["7", "7", "7"]
    assert {_form(request)[0]["prompt"] for request in sent} == {"a page of cursive lines"}


@pytest.mark.usefixtures("quick_retries")
def test_sglang_server_gives_a_page_up_once_the_server_has_been_away_for_its_patience() -> None:
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        raise httpx.ConnectError("Connection refused")

    server = _server(handler, patience=0.05)

    with pytest.raises(
        SGLangError,
        match=re.escape(f"the SGLang server at {URL} cannot be reached, tried for 0.05 s: Connection refused"),
    ):
        server.draw(_request(None), seed=0, settings=SGLANG)
    assert len(sent) >= 3


def test_sglang_server_with_no_patience_gives_a_page_up_the_first_time_the_server_is_away() -> None:
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        raise httpx.ConnectError("Connection refused")

    with pytest.raises(SGLangError, match=re.escape(f"the SGLang server at {URL} cannot be reached")):
        _server(handler, patience=0.0).draw(_request(None), seed=0, settings=SGLANG)
    assert len(sent) == 1


@pytest.mark.usefixtures("quick_retries")
@pytest.mark.parametrize(
    ("answer", "error"),
    [
        pytest.param(httpx.Response(500, text="Internal Server Error"), "answered 500", id="an-error"),
        pytest.param(httpx.ReadTimeout("timed out"), "did not answer within 1800 s", id="out-of-time"),
    ],
)
def test_sglang_server_never_sends_a_page_again_that_the_server_answered_or_ran_out_of_time_on(
    answer: httpx.Response | httpx.TransportError, error: str
) -> None:
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        if isinstance(answer, httpx.Response):
            return answer
        raise answer

    with pytest.raises(SGLangError, match=re.escape(error)):
        _server(handler).draw(_request(None), seed=0, settings=SGLANG)
    assert len(sent) == 1


def test_sglang_server_check_passes_a_healthy_server_and_refuses_one_that_is_not() -> None:
    healthy = _server(lambda request: httpx.Response(200 if request.url.path == "/health" else 404))
    starting = _server(lambda request: httpx.Response(503))

    healthy.check()
    with pytest.raises(
        SGLangError, match=re.escape(f"the SGLang server at {URL} is not healthy: /health answered 503")
    ):
        starting.check()


@pytest.fixture
def planned(opening_page: Path) -> dict[str, list[str]]:
    """A batch of one planned page, as the plan stage hands it to an actor: the opening's left page, planned whole."""
    page = PageJob(id="p", template=opening_page, text=TEXT, style=STYLE, side="left", page_pixels=250_000)
    [job] = crop_jobs(page, 0)
    return {"page": [page.model_dump_json()], "job": [job.model_dump_json()], "error": [""]}


@pytest.fixture
def sglang_draw(tiny_moss: Path, tiny_htr: Path) -> DrawConfig:
    """Drawing the tiny text-only MOSS-Image model's pages with an SGLang server, judged on the CPU."""
    return DrawConfig(model=tiny_moss, settings=SGLANG, judge=JudgeModel(model=str(tiny_htr)))


def _serving(monkeypatch: pytest.MonkeyPatch, handler: Handler) -> None:
    """Every actor's server is the fake one answering with ``handler``, and our pipeline is never loaded."""

    def not_ours(*args: object, **kwargs: object) -> None:
        raise AssertionError("the sglang engine loaded our pipeline")

    monkeypatch.setattr("diffu_runner.stages.SGLangServer", lambda url: _server(handler))
    monkeypatch.setattr("diffu_runner.stages.load_pipeline", not_ours)


def test_draw_actor_with_the_sglang_engine_draws_each_page_on_the_server_and_judges_and_labels_it_without_our_pipeline(
    sglang_draw: DrawConfig, planned: dict[str, list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    job = CropJob.model_validate_json(planned["job"][0])
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return _png_reply((job.plan.width, job.plan.height))

    _serving(monkeypatch, handler)

    [row] = DrawActor(sglang_draw, run="r", sglang_url=URL)(planned).to_pylist()

    fields, files = _form(sent[0])
    assert fields["prompt"] == page_request(job.plan, None, sample_size=SampleSize.HALF).prompt
    assert (fields["size"], fields["seed"], files) == (f"{job.plan.width}x{job.plan.height}", str(job.seed), {})
    assert row["error"] is None
    assert (row["id"], row["width"], row["height"], row["seed"]) == ("p", job.plan.width, job.plan.height, job.seed)
    assert row["image"] is not None
    assert [line["text"] for line in row["lines"]] == [job.plan.lines[k].text for k in job.plan.reading_order]
    assert ElementTree.fromstring(row["alto_xml"]).tag == "{http://www.loc.gov/standards/alto/ns-v4#}alto"


def test_draw_actor_with_the_sglang_engine_keeps_a_page_the_server_refused_as_its_row_with_the_error(
    sglang_draw: DrawConfig, planned: dict[str, list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    _serving(monkeypatch, lambda request: httpx.Response(500, text="the scheduler stopped"))

    [row] = DrawActor(sglang_draw, run="r", sglang_url=URL)(planned).to_pylist()

    assert (row["id"], row["image"]) == ("p", None)
    assert row["error"] == f"SGLangError: the SGLang server at {URL} answered 500: the scheduler stopped"


@pytest.mark.parametrize(
    ("setting", "why"),
    [
        pytest.param({"compile_blocks": True}, "compile_blocks (the server's request has no such field)", id="compile"),
        pytest.param({"precision": Precision.MXFP8}, "precision (", id="precision"),
        pytest.param({"text_encoder_precision": Precision.MXFP8}, "text_encoder_precision (", id="te-precision"),
        pytest.param({"aoti_package": Path("/blocks.pt2")}, "aoti_package (", id="aoti"),
        pytest.param({"sampler": "unipc"}, "sampler (", id="sampler"),
        pytest.param({"cache": {"kind": "first_block", "threshold": 0.05}}, "cache (", id="cache"),
        pytest.param({"sampling_shift": 3.0}, "sampling_shift (", id="shift"),
        pytest.param({"reference_guidance_scale": 2.0}, "reference_guidance_scale (", id="reference-guidance"),
        pytest.param({"guidance_stop": 0.5}, "guidance_stop (the server guides every step", id="guidance-stop"),
        pytest.param({"repair_passes": 1}, "repair_passes (a repair redraws latents inside our own", id="repair"),
        pytest.param({"fuse_loras": True}, "fuse_loras (the server draws with the model it serves)", id="fuse"),
    ],
)
def test_draw_settings_with_the_sglang_engine_refuse_each_setting_the_servers_request_cannot_carry(
    setting: dict[str, object], why: str
) -> None:
    with pytest.raises(ValueError, match=re.escape(f"the sglang engine cannot draw with {why}")):
        DrawSettings.model_validate({**SGLANG.model_dump(), **setting})


def test_draw_settings_with_the_sglang_engine_name_every_setting_they_refuse_at_once() -> None:
    with pytest.raises(ValueError, match=r"cannot draw with compile_blocks \(.*\); guidance_stop \(") as refused:
        DrawSettings(engine=Engine.SGLANG, compile_blocks=True)

    assert "sampler" not in str(refused.value)


def test_draw_settings_with_the_sglang_engine_take_guidance_on_every_step_and_the_defaults_otherwise() -> None:
    settings = DrawSettings(engine="sglang", guidance_stop=1.0)

    assert (settings.engine, settings.steps, settings.guidance_scale) == (Engine.SGLANG, 50, 2.0)


def test_load_pipeline_refuses_settings_that_draw_with_an_sglang_server(tiny_moss: Path) -> None:
    with pytest.raises(ValueError, match="draw with an SGLang server \\(engine sglang\\), not our pipeline"):
        load_pipeline(tiny_moss, crop_blocks, loras={}, settings=SGLANG)


def test_run_config_refuses_the_sglang_engine_without_a_server_and_a_server_without_the_sglang_engine(
    tiny_moss: Path,
) -> None:
    with pytest.raises(ValueError, match="the sglang engine draws each page with an SGLang server: give its"):
        RunConfig(draw=DrawConfig(model=tiny_moss, settings=SGLANG), gpus=0)
    with pytest.raises(ValueError, match=re.escape(f"an SGLang server ({URL}) draws only with the sglang engine")):
        RunConfig(draw=DrawConfig(model=tiny_moss, settings=DrawSettings(device="cpu")), gpus=0, sglang_url=URL)


def test_check_server_refuses_loras_with_the_sglang_engine_and_a_server_that_does_not_answer(
    tiny_moss: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with_lora = DrawConfig(model=tiny_moss, loras={"hand": Path("/hand")}, settings=SGLANG)
    down = DrawConfig(model=tiny_moss, settings=SGLANG)
    monkeypatch.setattr("diffu_runner.run.SGLangServer", lambda url: _server(lambda request: httpx.Response(502)))

    with pytest.raises(RunRefused, match="draws with the model the server serves, so with none of the LoRAs given"):
        check_server(RunConfig(draw=with_lora, gpus=0, sglang_url=URL))
    with pytest.raises(RunRefused, match="is not healthy: /health answered 502"):
        check_server(RunConfig(draw=down, gpus=0, sglang_url=URL))
