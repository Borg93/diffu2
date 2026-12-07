"""A second reader on the pages of the quality table (CURATION E89): how far it agrees with ours is a feature.

LightOnOCR-3 fine-tuned on the ground truth's training pages (``runs/htr/lightonocr3-all``; the five dev volumes and
the test pages are not among them) reads each page image of ``reader_quality_table.py``'s table as
``runs/htr/verify/lightonocr3_test_read.py`` reads: its "grounding" prompt, thinking off, greedy, at most 3,000 new
tokens. Appends a row a page, so a stopped run goes on.

    CUDA_VISIBLE_DEVICES=2 packages/htr_train/envs/minicpm/.venv/bin/python \
        runs/htr/curate/prototypes/reader_quality_second.py PAGES.jsonl CHECKPOINT OUT.jsonl
"""

import json
import os
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

MAX_NEW = int(os.environ.get("MAX_NEW", "3000"))
OWN_SET = Path("data/htr/lightonocr3_pages.dev.jsonl")  # a row of the reader's own set: its prompt is taken from it
DEVICE = os.environ.get("DEVICE", "cuda")
LIMIT = int(os.environ["LIMIT"]) if os.environ.get("LIMIT") else None


def pages(path: Path) -> list[tuple[str, str]]:
    """The pages to read: JSON lines of ``page`` and ``image`` (the quality table's two columns)."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]
    return [(row["page"], row["image"]) for row in rows]


def main() -> None:
    table, checkpoint, out = pages(Path(sys.argv[1])), sys.argv[2], Path(sys.argv[3])
    done = set()
    if out.exists():
        done = {json.loads(line)["id"] for line in out.read_text(encoding="utf-8").split("\n") if line}
    todo = [(page, image) for page, image in table if page not in done][:LIMIT]
    with OWN_SET.open(encoding="utf-8") as rows:
        prompt = json.loads(rows.readline())["messages"][0]["content"].replace("<image>", "")
    processor = AutoProcessor.from_pretrained(checkpoint)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(checkpoint, dtype=torch.bfloat16).to(DEVICE).eval()
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    chat = processor.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False)
    with out.open("a", encoding="utf-8") as lines:
        for count, (page, path) in enumerate(todo):
            with Image.open(path) as image:
                inputs = processor(text=[chat], images=[image.convert("RGB")], return_tensors="pt").to(DEVICE)
            started = time.perf_counter()
            with torch.inference_mode():
                ids = model.generate(**inputs, max_new_tokens=MAX_NEW, do_sample=False)
            new = ids[0, inputs["input_ids"].shape[1] :]
            row = {
                "id": page,
                "raw": processor.decode(new, skip_special_tokens=True),
                "tokens": int(new.shape[0]),
                "seconds": round(time.perf_counter() - started, 2),
            }
            lines.write(json.dumps(row, ensure_ascii=False) + "\n")
            lines.flush()
            if count % 100 == 0:
                print(count, page, row["tokens"], row["seconds"], flush=True)
    print(f"written {out}: {len(todo)} pages more")


if __name__ == "__main__":
    main()
