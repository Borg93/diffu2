"""Two serving configurations compared token by token with vLLM's trace replay (CURATION E99).

CER on a few hundred pages cannot see a small numeric change: two runs of one server already differ on a third of
the reads. Trace replay (vLLM docs: serving/online_serving/trace_replay.md) forces a given token sequence and returns
the model's own logprob and rank for each forced token, so the same reading is scored under each configuration.
The requests go the documented token-in way (renderer.md, token_in_token_out.md): the chat request is rendered by
/v1/chat/completions/render and the rendered request, with the sampling parameters changed, is sent to
/inference/v1/generate. The server needs --enable-scale-out --enable-trace-replay; one page in flight.

    python trace_compare.py free   URL IMAGES_DIR OUT.jsonl [N]          read each page freely (greedy), keep the tokens
    python trace_compare.py replay URL IMAGES_DIR TRACE.jsonl OUT.jsonl  force TRACE's tokens, keep logprobs and ranks
    python trace_compare.py diff   A.jsonl B.jsonl                       per token: logprob change, forced token no longer first

URL is the server's root (http://127.0.0.1:8013).
"""

import base64
import json
import math
import sys
from pathlib import Path

import httpx

PROMPT = "</s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>"
rows = lambda p: [json.loads(line) for line in Path(p).read_text().split("\n") if line.strip()]


def chat(image: Path) -> dict:
    data = base64.b64encode(image.read_bytes()).decode()
    content = [{"type": "text", "text": PROMPT}, {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + data}}]
    return {
        "model": "nemotron-parse",
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
        "max_tokens": 4000,
        "repetition_penalty": 1.0,
        "skip_special_tokens": False,
    }


def read(client: httpx.Client, url: str, image: Path, trace: list[int] | None) -> dict:
    rendered = client.post(f"{url}/v1/chat/completions/render", json=chat(image))
    rendered.raise_for_status()
    request = rendered.json()
    request.pop("request_id", None)
    params = dict(request["sampling_params"])
    params["logprobs"] = 1
    if trace is not None:
        params["trace_decode_token_ids"] = trace
        params["max_tokens"] = len(trace)  # the replay ends with the trace, also when the trace holds no end token
    request["sampling_params"] = params
    answer = client.post(f"{url}/inference/v1/generate", json=request)
    if answer.status_code != 200:
        raise RuntimeError(f"{image.name}: {answer.status_code} {answer.text[:500]}")
    choice = answer.json()["choices"][0]
    content = choice["logprobs"]["content"]
    first = [next((c for c in [e, *e["top_logprobs"]] if c.get("rank") == 1), e) for e in content]
    return {
        "id": image.stem,
        "finish": choice.get("finish_reason"),
        "tokens": choice["token_ids"],
        "logprobs": [e["logprob"] for e in content],
        "ranks": [e.get("rank") for e in content],
        "first": [c["token_id"] for c in first],
        "first_logprobs": [c["logprob"] for c in first],
    }


def run(mode: str, url: str, images: Path, out: Path, trace_file: str | None, limit: int | None) -> None:
    pages = sorted(images.glob("*.jpg"))
    traces = {r["id"]: r["tokens"] for r in rows(trace_file)} if trace_file else None
    if traces is not None:
        pages = [p for p in pages if p.stem in traces]
    pages = pages[:limit] if limit else pages
    with httpx.Client(timeout=600) as client, out.open("w") as sink:
        for n, image in enumerate(pages, 1):
            row = read(client, url, image, traces[image.stem] if traces is not None else None)
            sink.write(json.dumps(row) + "\n")
            sink.flush()
            if n % 25 == 0:
                print(f"{mode}: {n} of {len(pages)} pages", flush=True)
    print(f"{mode}: {len(pages)} pages -> {out}")


def diff(a_file: str, b_file: str) -> None:
    a = {r["id"]: r for r in rows(a_file)}
    b = {r["id"]: r for r in rows(b_file)}
    # the replay may be shorter or longer than the trace by its end token: compare the positions both hold
    both = [i for i in a if i in b]
    ids = [i for i in both if all(x == y for x, y in zip(a[i]["tokens"], b[i]["tokens"]))]
    uneven = sum(len(a[i]["tokens"]) != len(b[i]["tokens"]) for i in ids)
    print(f"{len(ids)} of {len(both)} pages hold the same tokens in both files ({uneven} of them with another length)")
    delta, flips, sure_flips, pages_with_flip, margins = [], 0, 0, 0, []
    for i in ids:
        page_flips = 0
        for la, lb, ra, rb, fb in zip(a[i]["logprobs"], b[i]["logprobs"], a[i]["ranks"], b[i]["ranks"], b[i]["first_logprobs"]):
            delta.append(abs(lb - la))
            if ra == 1 and rb != 1:
                flips += 1
                page_flips += 1
                sure_flips += la > math.log(0.9)
                margins.append(fb - lb)
        pages_with_flip += page_flips > 0
    if not delta:
        return
    delta.sort()
    q = lambda f: delta[min(len(delta) - 1, int(f * len(delta)))]
    print(f"tokens {len(delta)} | logprob change: mean {sum(delta) / len(delta):.5f}, median {q(0.5):.5f}, 99th {q(0.99):.4f}, 99.9th {q(0.999):.4f}, largest {delta[-1]:.3f}")
    print(
        f"forced token first in A, not first in B: {flips} tokens ({100 * flips / len(delta):.3f} %), on {pages_with_flip} of {len(ids)} pages;"
        f" {sure_flips} of them where A gave the token more than 0.9"
        + (f"; B's first choice leads the forced token by a median {sorted(margins)[len(margins) // 2]:.3f} in logprob" if margins else "")
    )


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "free":
        run(mode, sys.argv[2].rstrip("/"), Path(sys.argv[3]), Path(sys.argv[4]), None, int(sys.argv[5]) if len(sys.argv) > 5 else None)
    elif mode == "replay":
        run(mode, sys.argv[2].rstrip("/"), Path(sys.argv[3]), Path(sys.argv[5]), sys.argv[4], None)
    elif mode == "diff":
        diff(sys.argv[2], sys.argv[3])
    else:
        sys.exit(__doc__)
