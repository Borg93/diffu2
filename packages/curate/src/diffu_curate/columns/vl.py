"""A vision-language model describing scans by a fixed form (CURATION task 9, pilot), and the second pass that asks
again the two questions the form asked badly, each option defined (CURATION E19: with definitions the model tells a
table from running text in 33-35 of 35 scans judged by eye, against about half with the first form's bare option
names).

Each scan is sent whole, its longer side :data:`SIDE` px, to the model served by runs/htr/curate/serve_vl.sh, which
answers as JSON, asked for in the prompt as NVIDIA's cookbook does (a schema forced by the server gave broken JSON and
one answer for every opening under speculative decoding), thinking off unless asked for. Appends a row a scan to OUT,
skipping scans already there.

    uv run diffu-curate columns vl-describe SCANS.jsonl OUT.jsonl [PORT]  # vl_caption, vl_kind, vl_layout ...
    uv run diffu-curate columns vl-ask SCANS.jsonl OUT.jsonl [PORT]       # vl_writing_layout, vl_turned

SCANS.jsonl holds a row a scan with at least "image" (``vl-describe`` carries the other keys to the output).
"""

from __future__ import annotations

import base64
import io
import json
import re
import time
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

Image.MAX_IMAGE_PIXELS = None
SIDE = 1536  # the cookbook: 1536x1024 for documents
WORKERS = 64
MODEL = "nemotron-3.5-super-vl"
FORM = {
    "type": "object",
    "properties": {
        "caption": {"type": "string", "description": "One sentence, at most 25 words: what the scan shows."},
        "kind": {
            "type": "string",
            "enum": [
                "handwritten_text",
                "handwritten_table_or_ledger",
                "printed_or_typed_text",
                "sign_or_title_card",
                "blank",
                "cover_or_spine",
                "drawing_or_map",
                "other",
            ],
        },
        "layout": {
            "type": "string",
            "enum": [
                "single_page",
                "opening_both_pages_written",
                "opening_one_page_empty",
                "opening_both_pages_empty",
                "several_loose_sheets",
                "not_a_page",
            ],
        },
        "written_side": {"type": "string", "enum": ["left", "right", "both", "none", "not_an_opening"]},
        "text_columns": {
            "type": "integer",
            "minimum": 0,
            "maximum": 8,
            "description": "Columns of running text on the fullest page; 0 if none.",
        },
        "table_across_fold": {
            "type": "boolean",
            "description": "One table or ledger continues over both pages of the opening.",
        },
        "writing_at_fold": {
            "type": "boolean",
            "description": "Writing reaches within a finger's width of the fold or runs over it.",
        },
        "turned_writing": {"type": "boolean", "description": "Most writing is turned 90 or 180 degrees."},
        "fold_x": {
            "type": "number",
            "minimum": 0,
            "maximum": 1,
            "description": "Where the fold between the two pages is, as a share of the image's width from the left; "
            "0 if there is no fold.",
        },
    },
    "required": [
        "caption",
        "kind",
        "layout",
        "written_side",
        "text_columns",
        "table_across_fold",
        "writing_at_fold",
        "turned_writing",
        "fold_x",
    ],
    "additionalProperties": False,
}
DESCRIBE = (
    "This is a scan from a Swedish archive (1600-1900s), photographed or microfilmed. It may show one page, an "
    "opening of a bound volume (two facing pages with a fold between them), loose sheets, a sign or card laid in by "
    "the archive, a cover, or nothing. Judge what you see; do not transcribe the text. Return only JSON, no prose, "
    "with exactly these keys:\n"
)
KEYS = "\n".join(
    f'"{key}": '
    + (" | ".join(spec["enum"]) if "enum" in spec else spec["type"])
    + (f"  ({spec['description']})" if "description" in spec else "")
    for key, spec in FORM["properties"].items()
)
ASK = (
    "This is a scan from a Swedish archive. Answer two questions about the handwriting on it.\n"
    "1. writing_layout: is it laid out as a table or ledger, or as running text?\n"
    "   - table: ruled columns or rows, or short entries with numbers or amounts lined up in columns down the page.\n"
    "   - running_text: sentences in lines across the page, as in a letter, a court record or minutes, even if dense, "
    "with a margin, headings, dates or a few numbers.\n"
    "   - none: no handwriting (a sign, a cover, a blank).\n"
    "2. turned_writing: is any handwriting turned on its side or upside down against the rest?\n"
    "   - none: all writing runs the same way, upright.\n"
    "   - some: a note, an address or a margin entry is turned, the rest is upright.\n"
    "   - most: most of the writing is on its side or upside down as the scan lies.\n"
    'Return only JSON: {"layout": "table" | "running_text" | "none", "turned_writing": "none" | "some" | "most"}'
)
FENCE = re.compile(r"^```(?:json)?|```$", flags=re.M)


def _jpeg(image: str) -> str:
    """The scan at ``image``, its longer side :data:`SIDE` px, as base64 JPEG."""
    with Image.open(image) as scan:
        scan.draft("RGB", (SIDE * 2, SIDE * 2))
        scan = scan.convert("RGB")
        scan.thumbnail((SIDE, SIDE))
        held = io.BytesIO()
        scan.save(held, "JPEG", quality=85)
    return base64.b64encode(held.getvalue()).decode()


def _chat(url: str, prompt: str, image: str, max_tokens: int, think: bool) -> dict:
    """The server's whole reply to ``prompt`` with the scan at ``image``."""
    body = {
        "model": MODEL,
        "temperature": 0.6,
        "top_p": 0.95,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": think},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + _jpeg(image)}},
                ],
            }
        ],
    }
    request = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as answer:
        return json.load(answer)


def describe(row: dict, url: str, think: bool = False) -> dict:
    """``row`` with the model's answers to :data:`FORM`, the tokens and the seconds, or with the error."""
    started = time.perf_counter()
    try:
        reply = _chat(url, DESCRIBE + KEYS, row["image"], 4096 if think else 600, think)
        text = FENCE.sub("", (reply["choices"][0]["message"]["content"] or "").strip())
        return {
            **row,
            **json.loads(text.strip()),
            "tokens_in": reply["usage"]["prompt_tokens"],
            "tokens_out": reply["usage"]["completion_tokens"],
            "seconds": round(time.perf_counter() - started, 2),
        }
    except (OSError, ValueError, KeyError) as error:
        return {**row, "error": f"{type(error).__name__}: {error}"[:300]}


def ask(row: dict, url: str) -> dict:
    """The scan's writing layout and turned writing by :data:`ASK`, or the error."""
    try:
        reply = _chat(url, ASK, row["image"], 120, False)
        text = reply["choices"][0]["message"]["content"] or ""
        said = json.loads(FENCE.sub("", text.strip()).strip())
        return {"image": row["image"], "writing_layout": said["layout"], "turned": said["turned_writing"]}
    except (OSError, ValueError, KeyError) as error:
        return {"image": row["image"], "error": f"{type(error).__name__}: {error}"[:200]}


def run_scans(scans: Path, out: Path, port: str, answer: Callable[[dict, str], dict], every: int) -> None:
    """Answer every scan of ``scans`` not yet in ``out`` by ``answer`` with :data:`WORKERS` requests at a time,
    appending each row to ``out`` as it comes, and say how far it is every ``every`` scans."""
    # a row with an error (the server stopped under a request) is asked again
    done = {row["image"] for row in map(json.loads, out.open()) if "error" not in row} if out.exists() else set()
    rows = [row for row in map(json.loads, scans.open()) if row["image"] not in done]
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    started = time.time()
    with ThreadPoolExecutor(WORKERS) as pool, out.open("a", encoding="utf-8") as held:
        for count, row in enumerate(pool.map(lambda r: answer(r, url), rows), 1):
            held.write(json.dumps(row, ensure_ascii=False) + "\n")
            held.flush()
            if count % every == 0 or count == len(rows):
                print(f"{count} of {len(rows)} scans, {count / (time.time() - started):.2f} a second", flush=True)
