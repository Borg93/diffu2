"""Read the test pages with other request settings than the card's, to try repetition-stop settings.

    REQUEST='{"repetition_detection": {...}, "max_tokens": 4000}' python stop_test.py URL IMAGES_DIR OUT.jsonl CONCURRENCY

REQUEST is merged over the card's request (speed_bench.body). One line a page: id, tokens, finish, raw.
"""

import asyncio
import json
import os
import sys
from pathlib import Path

import httpx
from speed_bench import body


async def main() -> None:
    url, images, out, flight = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
    over = json.loads(os.environ.get("REQUEST", "{}"))
    gate = asyncio.Semaphore(flight)

    async def read(client: httpx.AsyncClient, image: Path) -> dict:
        request = body(image) | over
        for key in [k for k, v in over.items() if v is None]:
            request.pop(key)
        async with gate:
            response = await client.post(f"{url}/chat/completions", json=request)
        response.raise_for_status()
        answer = response.json()
        choice = answer["choices"][0]
        return {
            "id": image.stem,
            "tokens": answer["usage"]["completion_tokens"],
            "finish": choice["finish_reason"],
            "raw": choice["message"]["content"],
        }

    async with httpx.AsyncClient(timeout=1200) as client:
        rows = await asyncio.gather(*(read(client, image) for image in sorted(images.glob("*.jpg"))))
    out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    print(len(rows), "pages;", sum(r["finish"] != "stop" for r in rows), "not stopped by the end token")


asyncio.run(main())
