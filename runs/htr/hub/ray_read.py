"""The benchmark's read through Ray Data: the shape of the production read (Ray Data in front of vLLM servers; E99).

    python ray_read.py URL[,URL...] IMAGES_DIR OUT.jsonl IN_FLIGHT [WARMUP_DIR]

The same request (speed_bench.body), rows and summary line as speed_bench.py, so the two clients can be compared on
one server. IN_FLIGHT is pages in flight at each server; each server has an actor (a process) of its own and a block of the pages.

Why not ``ray.data.llm``'s HttpRequestProcessorConfig: measured against a stub server (Ray 2.59.0, 11 Dec) it sends
the requests of a batch one after the other (batch of 16, one actor: 1 request in flight; batches of 1: 4, Ray
Data's default for async batch functions), so it cannot keep a server's 128 slots full. Here one actor holds the
window itself: an asyncio semaphore of IN_FLIGHT a server, shared by the batches Ray Data runs at once in the actor
(4), with batches of IN_FLIGHT rows, so a finished page is replaced at once as long as the block has rows left.
"""

import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

import httpx
import ray
from ray.util.queue import Queue

import speed_bench


class Reader:
    """One actor a server: it takes its server's URL from the queue when it starts, and holds that server's window."""

    def __init__(self, urls, in_flight: int):
        self.url = urls.get(timeout=60)
        self.client = httpx.AsyncClient(timeout=600, limits=httpx.Limits(max_connections=in_flight))
        self.gate = asyncio.Semaphore(in_flight)

    async def read(self, path: str) -> dict:
        image = Path(path)
        async with self.gate:
            start = time.time()
            for attempt in range(3):  # a connection the server closed while it sat idle in the pool: send again
                try:
                    response = await self.client.post(f"{self.url}/chat/completions", json=speed_bench.body(image))
                    break
                except httpx.TransportError:
                    if attempt == 2:
                        raise
            end = time.time()
        response.raise_for_status()
        answer = response.json()
        choice = answer["choices"][0]
        return {
            "id": image.stem,
            "seconds": end - start,
            "tokens": answer["usage"]["completion_tokens"],
            "finish": choice["finish_reason"],
            "raw": choice["message"]["content"] or "",
            "start": start,
            "end": end,
        }

    async def __call__(self, batch: dict):
        rows = await asyncio.gather(*(self.read(str(p)) for p in batch["path"]))
        yield {key: [row[key] for row in rows] for key in rows[0]}


def read_all(pages: list[Path], urls: list[str], in_flight: int) -> list[dict]:
    items = [{"path": str(page)} for page in pages]
    queue = Queue()
    for url in urls:
        queue.put(url)
    # a block a server: a window empties only at its block's end (production: blocks of many thousand pages)
    data = ray.data.from_items(items, override_num_blocks=len(urls)).map_batches(
        Reader,
        fn_constructor_kwargs={"urls": queue, "in_flight": in_flight},
        batch_size=in_flight,
        compute=ray.data.ActorPoolStrategy(size=len(urls)),
        num_cpus=1,
    )
    rows = data.take_all()
    queue.shutdown()
    return rows


def main() -> None:
    urls, images, out, in_flight = sys.argv[1].split(","), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
    ray.init(num_cpus=4, include_dashboard=False, log_to_driver=False)
    ray.data.DataContext.get_current().enable_progress_bars = False
    if len(sys.argv) > 5:
        read_all(sorted(Path(sys.argv[5]).glob("*.jpg")), urls, in_flight)
    start = time.perf_counter()
    rows = read_all(sorted(images.glob("*.jpg")), urls, in_flight)
    wall_ray = time.perf_counter() - start
    wall = max(r["end"] for r in rows) - min(r["start"] for r in rows)  # first request sent to last answer
    keep = ("id", "seconds", "tokens", "finish", "raw")
    out.write_text("".join(json.dumps({k: r[k] for k in keep}, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    seconds = sorted(r["seconds"] for r in rows)
    tokens = sum(r["tokens"] for r in rows)
    print(
        json.dumps(
            {
                "concurrency": in_flight,
                "pages": len(rows),
                "wall_s": round(wall, 1),
                "pages_per_s": round(len(rows) / wall, 2),
                "median_s": round(statistics.median(seconds), 2),
                "p90_s": round(seconds[int(0.9 * len(seconds))], 2),
                "tokens_per_s": round(tokens / wall),
                "not_stopped": sum(r["finish"] != "stop" for r in rows),
                "client": "ray",
                "wall_with_actor_start_s": round(wall_ray, 1),
            }
        )
    )


if __name__ == "__main__":
    main()
