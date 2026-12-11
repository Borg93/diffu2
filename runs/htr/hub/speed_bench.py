"""Time the published reader in vLLM on the 200 test pages: the card's request, N pages in flight.

    python speed_bench.py URL IMAGES_DIR OUT.jsonl CONCURRENCY [WARMUP_DIR]

Warm-up pages (other images, so no test page is cached by the server) are sent first and not timed.
Prints pages a second, median and p90 seconds a page, output tokens a second; writes one line a page.
REQUEST='{"repetition_penalty": 1.0, "repetition_detection": null}' changes the request (JSON merged over the card's).

SPEC_PER_PAGE=1 (one page in flight only): vLLM's draft counters are read before and after each page, so each row
also holds the drafts and accepted tokens of that page (as specbench keeps llama-server's per-request timings; vLLM
gives no per-request figures). The counter reads lie between requests, outside each page's timed seconds.
"""

import asyncio
import base64
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path

import httpx

PROMPT = "</s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>"
# REQUEST: JSON merged over the card's request; a null value takes a key out (E98: another repetition rule)
OVER = json.loads(os.environ.get("REQUEST", "{}"))


def body(image: Path) -> dict:
    data = base64.b64encode(image.read_bytes()).decode()
    request = _card_request(data)
    for key in [key for key, value in OVER.items() if value is None]:
        request.pop(key, None)
    return request


def _card_request(data: str) -> dict:
    return {
        "model": "nemotron-parse",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": PROMPT},
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + data}},
                ],
            }
        ],
        "temperature": 0,
        "max_tokens": 8744,
        "top_k": 1,
        "repetition_penalty": 1.1,
        "skip_special_tokens": False,
        "repetition_detection": {"min_pattern_size": 4, "max_pattern_size": 120, "min_count": 6},
    } | {key: value for key, value in OVER.items() if value is not None}


SPEC = re.compile(r"^vllm:spec_decode_num_(drafts|draft_tokens|accepted_tokens)_total\{[^}]*\} ([0-9.e+]+)$", re.M)


async def counters(client: httpx.AsyncClient, url: str) -> dict[str, float]:
    text = (await client.get(url.removesuffix("/v1") + "/metrics")).text
    totals: dict[str, float] = {}
    for name, value in SPEC.findall(text):
        totals[name] = totals.get(name, 0.0) + float(value)
    return totals


async def read(
    client: httpx.AsyncClient, url: str, image: Path, gate: asyncio.Semaphore, per_page: bool = False
) -> dict:
    async with gate:
        before = await counters(client, url) if per_page else {}
        start = time.perf_counter()
        response = await client.post(f"{url}/chat/completions", json=body(image))
        seconds = time.perf_counter() - start
        after = await counters(client, url) if per_page else {}
    response.raise_for_status()
    answer = response.json()
    row = {
        "id": image.stem,
        "seconds": seconds,
        "tokens": answer["usage"]["completion_tokens"],
        "finish": answer["choices"][0]["finish_reason"],
        "raw": answer["choices"][0]["message"]["content"],
    }
    if per_page:
        row.update(
            {
                name: int(after.get(name, 0) - before.get(name, 0))
                for name in ("drafts", "draft_tokens", "accepted_tokens")
            }
        )
    return row


async def main() -> None:
    url, images, out, concurrency = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
    pages = sorted(images.glob("*.jpg"))
    async with httpx.AsyncClient(timeout=600) as client:
        if len(sys.argv) > 5:
            warm = sorted(Path(sys.argv[5]).glob("*.jpg"))
            await asyncio.gather(*(read(client, url, p, asyncio.Semaphore(concurrency)) for p in warm))
        gate = asyncio.Semaphore(concurrency)
        start = time.perf_counter()
        per_page = os.environ.get("SPEC_PER_PAGE") == "1" and concurrency == 1
        rows = await asyncio.gather(*(read(client, url, p, gate, per_page) for p in pages))
        wall = time.perf_counter() - start
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    seconds = sorted(r["seconds"] for r in rows)
    tokens = sum(r["tokens"] for r in rows)
    print(
        json.dumps(
            {
                "concurrency": concurrency,
                "pages": len(rows),
                "wall_s": round(wall, 1),
                "pages_per_s": round(len(rows) / wall, 2),
                "median_s": round(statistics.median(seconds), 2),
                "p90_s": round(seconds[int(0.9 * len(seconds))], 2),
                "tokens_per_s": round(tokens / wall),
                "not_stopped": sum(r["finish"] != "stop" for r in rows),
            }
        )
    )


if __name__ == "__main__":
    asyncio.run(main())
