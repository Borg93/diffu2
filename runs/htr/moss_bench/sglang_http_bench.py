"""The captured pages (capture_generate.py) drawn by an SGLang Diffusion HTTP server, one request a page (1 Dec).

What sglang_bench.py does in-process with DiffGenerator, through the server a production run would call:
POST /v1/images/edits (multipart) with the page's prompt, its sample page, its size, its own noise seed on a CPU
generator (captured/seeds.json, as diffu-generate draws it), 28 steps and guidance 2. The server's sampling defaults
are the plugin's (guidance on every step: /edits forwards no guidance_stop). Saves each page as PNG (as returned) and
as JPEG (quality 95, as sglang_bench.py saves, for score_sglang.py) and prints one JSON line a page: its seconds, or
the error it got in place of a page (the HTTP status and the reply's start, or that no reply came) and after how long.

    python sglang_http_bench.py URL CAPTURE_DIR OUT_DIR [PAGES] ['<extra form fields as JSON>']

FIRST_PAGE=K (4 Dec) draws pages K to PAGES-1 only: a run goes on after its first pages have been looked at.
"""

import base64
import io
import json
import os
import sys
import time
from pathlib import Path

import requests
from PIL import Image


def main() -> None:
    url, captured, out = sys.argv[1].rstrip("/"), Path(sys.argv[2]), Path(sys.argv[3])
    pages = int(sys.argv[4]) if len(sys.argv) > 4 else len(list(captured.glob("page_*.txt")))
    extra = json.loads(sys.argv[5]) if len(sys.argv) > 5 else {}
    seeds = json.loads((captured / "seeds.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    for k in range(int(os.environ.get("FIRST_PAGE", "0")), pages):
        size = json.loads((captured / f"page_{k}.json").read_text())
        form = {
            "prompt": (captured / f"page_{k}.txt").read_text(encoding="utf-8"),
            "size": f"{size['width']}x{size['height']}",
            "seed": str(seeds[str(k)]),
            "generator_device": "cpu",
            "num_inference_steps": "28",
            "guidance_scale": "2.0",
            "response_format": "b64_json",
            "output_format": "png",
            **{name: str(value) for name, value in extra.items()},
        }
        began = time.time()
        files = {"image": ("sample.png", (captured / f"page_{k}.png").read_bytes(), "image/png")}
        try:
            reply = requests.post(f"{url}/v1/images/edits", data=form, files=files, timeout=1800)
        except requests.RequestException as error:  # the server went away while it drew
            after = round(time.time() - began, 2)
            print(json.dumps({"page": k, "error": f"no reply: {error}"[:400], "after_seconds": after}), flush=True)
            continue
        seconds = round(time.time() - began, 2)
        if reply.status_code != 200:
            failed = {"page": k, "error": f"HTTP {reply.status_code}: {reply.text[:300]}", "after_seconds": seconds}
            print(json.dumps(failed), flush=True)
            continue
        png = base64.b64decode(reply.json()["data"][0]["b64_json"])
        (out / f"page_{k}.png").write_bytes(png)
        image = Image.open(io.BytesIO(png)).convert("RGB")
        image.save(out / f"page_{k}.jpg", quality=95)
        print(json.dumps({"page": k, "seconds": seconds, "drawn": list(image.size), **size}), flush=True)


if __name__ == "__main__":
    main()
