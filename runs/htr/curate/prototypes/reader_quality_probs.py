"""The reader's own certainty, token by token, on the pages of the quality table (CURATION E89).

Reads each page of ``reader_quality_table.py``'s table again as the table's readings were made (Transformers, greedy
with the generation config, no 10-gram twice, at most 4,000 new tokens) and keeps what the pool read threw away: for
every written token the probability the network gave it and the runner-up, and the entropy over the vocabulary, from
the logits before the repetition rules touch them. Appends a row a page, so a stopped run goes on.

    CUDA_VISIBLE_DEVICES=2 packages/htr_train/envs/nemotron_parse/.venv/bin/python \
        runs/htr/curate/prototypes/reader_quality_probs.py PAGES.jsonl VIEW OUT.jsonl
"""

import json
import os
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

MAX_NEW = int(os.environ.get("MAX_NEW", "4000"))
NO_REPEAT = 10
PROMPT = "</s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>"
DEVICE = os.environ.get("DEVICE", "cuda")
LIMIT = int(os.environ["LIMIT"]) if os.environ.get("LIMIT") else None


def clean(raw: str) -> str:
    return raw.replace("</s>", "").replace("<s>", "").replace("<pad>", "")


def pages(path: Path) -> list[tuple[str, str]]:
    """The pages to read: JSON lines of ``page`` and ``image`` (the quality table's two columns)."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]
    return [(row["page"], row["image"]) for row in rows]


def main() -> None:
    table, view, out = pages(Path(sys.argv[1])), Path(sys.argv[2]), Path(sys.argv[3])
    done = set()
    if out.exists():
        done = {json.loads(line)["id"] for line in out.read_text(encoding="utf-8").split("\n") if line}
    todo = [(page, image) for page, image in table if page not in done][:LIMIT]
    processor = AutoProcessor.from_pretrained(view, trust_remote_code=True)
    model = AutoModel.from_pretrained(view, trust_remote_code=True, dtype=torch.bfloat16).to(DEVICE).eval()
    with out.open("a", encoding="utf-8") as lines:
        for count, (page, path) in enumerate(todo):
            with Image.open(path) as image:
                inputs = processor(
                    images=[image.convert("RGB")], text=PROMPT, return_tensors="pt", add_special_tokens=False
                ).to(DEVICE)
            started = time.perf_counter()
            with torch.inference_mode():
                answer = model.generate(
                    **inputs,
                    max_new_tokens=MAX_NEW,
                    no_repeat_ngram_size=NO_REPEAT,
                    return_dict_in_generate=True,
                    output_logits=True,
                )
            logits = torch.stack(answer.logits, dim=1)[0].float()
            ids = answer.sequences[0, -logits.shape[0] :]
            logp = logits.log_softmax(dim=-1)
            best = logp.topk(2, dim=-1).values
            text = processor.batch_decode(answer.sequences, skip_special_tokens=False)[0].split(PROMPT, 1)[-1]
            row = {
                "id": page,
                "raw": clean(text),
                "tokens": int(ids.shape[0]),
                "seconds": round(time.perf_counter() - started, 2),
                "ids": ids.tolist(),
                "pieces": processor.tokenizer.convert_ids_to_tokens(ids.tolist()),
                "logp": [round(v, 4) for v in logp.gather(1, ids[:, None])[:, 0].tolist()],
                "logp_first": [round(v, 4) for v in best[:, 0].tolist()],
                "logp_second": [round(v, 4) for v in best[:, 1].tolist()],
                "entropy": [round(v, 4) for v in (-(logp.exp() * logp).sum(dim=-1)).tolist()],
            }
            lines.write(json.dumps(row, ensure_ascii=False) + "\n")
            lines.flush()
            if count % 100 == 0:
                print(count, page, row["tokens"], row["seconds"], flush=True)
    print(f"written {out}: {len(todo)} pages more")


if __name__ == "__main__":
    main()
