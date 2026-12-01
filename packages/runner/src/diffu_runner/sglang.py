"""A client of an SGLang Diffusion HTTP server with the ``diffu_sglang_moss`` plugin, which draws a crop for a run's
actor in place of our pipeline (``DrawSettings.engine`` ``sglang``).

The server draws the page our pipeline draws when it is sent the same prompt, sized sample, size and noise seed on a
CPU generator (:mod:`diffu_page.draw.request`): a ``POST /v1/images/edits`` multipart form with the sample as the
``image`` file (none without a reference) and every other field a string, answered with the drawn PNG as base64 JSON.
"""

from __future__ import annotations

import base64
import io

import httpx
from PIL import Image, UnidentifiedImageError

from diffu_moss.modular_pipelines.moss.denoise import GUIDANCE_SCALE
from diffu_moss.modular_pipelines.moss.encoders import NEGATIVE_PROMPT
from diffu_page.draw.pipeline import DrawSettings
from diffu_page.draw.request import PageRequest

EDITS = "/v1/images/edits"
HEALTH = "/health"
BODY_SHOWN = 400  # characters of a failed reply's body an error carries


class SGLangError(RuntimeError):
    """An SGLang server that is not there, refused a request, or answered with something other than the page asked
    for."""


class SGLangServer:
    """The SGLang Diffusion server at ``url``, over one HTTP connection pool.

    Args:
        url: The server's base URL (``http://host:port``).
        timeout: Seconds a request may take: a page is drawn before the reply comes.
        transport: The HTTP transport (tests give an ``httpx.MockTransport``); the network when None.
    """

    def __init__(self, url: str, *, timeout: float = 1800.0, transport: httpx.BaseTransport | None = None) -> None:
        self.url = url.rstrip("/")
        self._client = httpx.Client(base_url=self.url, timeout=timeout, transport=transport)

    def check(self) -> None:
        """Check the server answers its health check.

        Raises:
            SGLangError: If it cannot be reached or does not answer 200.
        """
        try:
            reply = self._client.get(HEALTH)
        except httpx.HTTPError as error:
            raise SGLangError(f"the SGLang server at {self.url} cannot be reached: {error}") from error
        if reply.status_code != httpx.codes.OK:
            raise SGLangError(f"the SGLang server at {self.url} is not healthy: {HEALTH} answered {reply.status_code}")

    def draw(self, request: PageRequest, *, seed: int, settings: DrawSettings) -> Image.Image:
        """The page ``request`` asks for, drawn by the server from noise seed ``seed`` on a CPU generator in
        ``settings.steps`` steps, guided at ``settings.guidance_scale`` (MOSS-Image's own when None) away from
        MOSS-Image's negative prompt.

        Raises:
            SGLangError: If the server cannot be reached, answers other than 200 (the error carries its status and the
                start of its body), or its reply holds no image of the size asked for.
        """
        guidance_scale = GUIDANCE_SCALE if settings.guidance_scale is None else settings.guidance_scale
        fields = {
            "prompt": request.prompt,
            "size": f"{request.width}x{request.height}",
            "seed": str(seed),
            "generator_device": "cpu",
            "num_inference_steps": str(settings.steps),
            "guidance_scale": str(guidance_scale),
            "negative_prompt": NEGATIVE_PROMPT,
            "response_format": "b64_json",
            "output_format": "png",
        }
        # every field a part of its own with no file name, so the form is multipart with or without a sample
        parts: list[tuple[str, tuple[str | None, str | bytes, str | None]]] = [
            (name, (None, value, None)) for name, value in fields.items()
        ]
        if request.sample is not None:
            png = io.BytesIO()
            request.sample.save(png, format="PNG")
            parts.append(("image", ("sample.png", png.getvalue(), "image/png")))
        try:
            reply = self._client.post(EDITS, files=parts)
        except httpx.HTTPError as error:
            raise SGLangError(f"the SGLang server at {self.url} cannot be reached: {error}") from error
        if reply.status_code != httpx.codes.OK:
            raise SGLangError(
                f"the SGLang server at {self.url} answered {reply.status_code}: {reply.text[:BODY_SHOWN]}"
            )
        try:
            encoded = reply.json()["data"][0]["b64_json"]
            image = Image.open(io.BytesIO(base64.b64decode(encoded, validate=True)))
            image = image.convert("RGB")
        except (
            ValueError,
            KeyError,
            IndexError,
            TypeError,
            UnidentifiedImageError,
        ) as error:  # a bad base64 is a ValueError
            raise SGLangError(
                f"the SGLang server at {self.url} answered with no PNG image: {reply.text[:BODY_SHOWN]}"
            ) from error
        if image.size != (request.width, request.height):
            raise SGLangError(
                f"the SGLang server at {self.url} drew {image.width}x{image.height} px, not the "
                f"{request.width}x{request.height} px asked for"
            )
        return image

    def close(self) -> None:
        """Close the connection pool."""
        self._client.close()
