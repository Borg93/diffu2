"""The LightOnOCR-3 run's best checkpoint reading the 200 test pages the Unlimited-OCR 2 read drew (same pages, by id),
asked "grounding" as its chat template asks, thinking off, greedy, at most MAX_NEW tokens; writes each reading's text
(labels and boxes left out) beside the ground truth's, as one shard.

    CUDA_VISIBLE_DEVICES=1 packages/htr_train/envs/minicpm/.venv/bin/python runs/htr/verify/lightonocr3_test_read.py CKPT SHARD SHARDS OUT
"""
import json
import re
import sys
import time

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration


def split_rows(text: str) -> list[str]:
    """The rows of a JSON-lines text, split at "\\n" alone (not splitlines: a label may hold U+0085 or U+2028)."""
    return text.split("\n")[:-1] if text.endswith("\n") or not text else text.split("\n")


MAX_NEW = 3000
ckpt, shard, shards, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
wanted = [json.loads(l)["id"] for f in ("runs/htr/uocr2/test_read/shard0.jsonl", "runs/htr/uocr2/test_read/shard1.jsonl")
          for l in open(f, encoding="utf-8")]
rows = split_rows(open("data/htr/lightonocr3_pages.test.jsonl", encoding="utf-8").read())
metas = [json.loads(l) for l in open("data/htr/lightonocr3_pages.test.meta.jsonl", encoding="utf-8")]
index = {m["id"]: i for i, m in enumerate(metas)}
picked = [index[i] for i in sorted(wanted) if i in index][shard::shards]
processor = AutoProcessor.from_pretrained(ckpt)
model = Qwen3_5ForConditionalGeneration.from_pretrained(ckpt, dtype=torch.bfloat16).cuda().eval()


def text(answer: str) -> str:
    return " ".join(re.sub(r"!\[[a-z_]+\]\([0-9, ]+\)", "\n", answer).replace("#", " ").split())


with open(out, "w", encoding="utf-8") as f:
    for i in picked:
        row = json.loads(rows[i])
        prompt = row["messages"][0]["content"].replace("<image>", "")
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        chat = processor.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False)
        inputs = processor(text=[chat], images=[Image.open(row["images"][0]).convert("RGB")], return_tensors="pt").to("cuda")
        started = time.perf_counter()
        with torch.inference_mode():
            ids = model.generate(**inputs, max_new_tokens=MAX_NEW, do_sample=False)
        reading = processor.decode(ids[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        f.write(json.dumps({"id": metas[i]["id"], "subset": metas[i]["collection"],
                            "text": text(row["messages"][1]["content"]), "prediction": text(reading), "raw": reading,
                            "seconds": round(time.perf_counter() - started, 2)}, ensure_ascii=False) + "\n")
        f.flush()
