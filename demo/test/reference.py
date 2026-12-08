"""Python's side of the Node check (test/step_a.ts): what the JavaScript runner must reproduce.

    CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 nice -n 10 \
      /mnt/scratch/gabriel/envs/onnx_parse/bin/python demo/test/reference.py \
      --out /tmp/htr_step_a --pages 0,1,2 --tokens 100

Writes into --out, for each case NAME:

  NAME.rgb                 the decoded image, height x width x 3 bytes (Pillow's decoding, so that the check does
                           not depend on a JPEG decoder)
  NAME.pixel_values.f32    the processor's packed patches [N, 768], float32
  NAME.pos_wy.f32 / NAME.pos_wx.f32   run_onnx.position_weights of the page's rows and columns
  cases.json               sizes, prompt ids, the SHA-256 of the decoded pixels and, for the pages to decode, the
                           first --tokens new ids of the Python ONNX runner under the published rule
                           (run_onnx.greedy, PUBLISHED), for each pack of --pack
  made_crop_512x384.png, made_dense_512x384.png   small crops of the first and the second page (--pages), for
                           the browser check in the container (e2e/)
  answers.json             rows of the read files: new ids, the cleaned text, and the blocks as the model folder's
                           postprocessing.extract_classes_bboxes splits them

The cases are test pages (--pages: line numbers of the split) and, for the resize and padding paths that the
test pages do not reach (they are already 2,048 px high), images made from the first page: enlarged, wide, tall,
small and odd-sized. --decode names the made images to decode too (the small crops, quick on any backend).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from transformers import AutoProcessor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "runs" / "htr" / "onnx"))  # read_split.py, run_onnx.py

from read_split import DATA, pages  # noqa: E402
from run_onnx import PUBLISHED, encode_page, greedy, load_sessions, position_weights  # noqa: E402

MODEL = Path("/mnt/scratch/gabriel/htr/hub_stage_1207/from_hub/reader")
PACKS = Path("/mnt/scratch/gabriel/htr/onnx_1207")
REFERENCE = Path("/mnt/scratch/gabriel/htr/rlvr/eval/full_1206_2231_s1024/reads/hf_norepeat10.test.jsonl")


def made_images(first: Image.Image, second: Image.Image | None) -> dict[str, Image.Image]:
    """Images that reach the resize (both passes, width only, height only) and the padding paths; small crops."""
    width, height = first.size
    dense = {} if second is None else {"made_dense_512x384": second.crop((60, 80, 60 + 512, 80 + 384))}
    return dense | {
        "made_enlarged": first.resize((round(width * 1.37), round(height * 1.37)), Image.Resampling.LANCZOS),
        "made_wide": first.crop((0, 300, width, 1100)).resize((2301, 1255), Image.Resampling.BICUBIC),
        "made_tall": first.crop((200, 0, 900, 2048)).resize((911, 2666), Image.Resampling.BICUBIC),
        "made_small": first.crop((301, 407, 301 + 517, 407 + 389)),
        "made_crop_512x384": first.crop((256, 512, 256 + 512, 512 + 384)),
    }


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text("utf-8").split("\n") if line.strip()]


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location(f"reader_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def answers(out: Path) -> None:
    # postprocessing.extract_classes_bboxes(text) is adapter.extract_classes_bboxes(clean_raw_output(text)); its
    # package also imports table code that needs bs4, so the two modules it uses are loaded by path.
    engine = MODEL / "nemotron_parse" / "engine"
    markdown, cleanup = (load_module(engine / name) for name in ("markdown.py", "text_cleanup.py"))

    def extract_classes_bboxes(text: str):
        return markdown.extract_classes_bboxes(cleanup.dedupe_exact_elements(cleanup.repair_empty_prefix(text or "")))

    rows = []
    for path in [REFERENCE, *sorted((PACKS / "reads").glob("*.jsonl"))]:
        for row in jsonl(path):
            classes, boxes, texts = extract_classes_bboxes(row["raw"])
            rows.append({
                "file": path.name, "id": row["id"], "new_ids": row.get("new_ids"), "raw": row["raw"],
                "blocks": [{"cls": c, "box": list(b), "text": t} for c, b, t in zip(classes, boxes, texts, strict=True)],
            })
    (out / "answers.json").write_text(json.dumps(rows, ensure_ascii=False), "utf-8")
    print("answers", len(rows), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--pages", default="0,1,2", help="line numbers of the test split")
    parser.add_argument("--pack", default="fp32_web", help="packs to decode with, comma-separated")
    parser.add_argument("--decode", default="", help="made images to decode too, comma-separated names")
    parser.add_argument("--no-page-decode", action="store_true", help="decode only the images of --decode")
    parser.add_argument("--tokens", type=int, default=100, help="new tokens of the Python ONNX runner; 0: none")
    parser.add_argument("--image", type=Path, action="append", default=[], help="more images (preprocessing and tokens)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    answers(args.out)
    processor = AutoProcessor.from_pretrained(str(MODEL), trust_remote_code=True)
    rows = pages(DATA, "test")
    chosen = [rows[int(index)] for index in args.pages.split(",") if index != ""]
    images: dict[str, tuple[Image.Image, bool, str]] = {}
    sources: dict[str, str] = {}
    for row in chosen:
        with Image.open(row["image"]) as image:
            images[row["id"]] = (image.convert("RGB"), not args.no_page_decode, row["prompt"])
        sources[row["id"]] = row["image"]
    for path in args.image:
        with Image.open(path) as image:
            images[path.stem] = (image.convert("RGB"), True, chosen[0]["prompt"] if chosen else rows[0]["prompt"])
        sources[path.stem] = str(path)
    if chosen:
        second = images[chosen[1]["id"]][0] if len(chosen) > 1 else None
        for name, image in made_images(images[chosen[0]["id"]][0], second).items():
            images[name] = (image, name in args.decode.split(","), chosen[0]["prompt"])
            if "x384" in name:  # the small crops, as lossless files for the browser check
                image.save(args.out / f"{name}.png")
                sources[name] = str(args.out / f"{name}.png")
    packs = [name for name in args.pack.split(",") if name] if args.tokens else []
    cases = []
    by_pack: dict[str, dict[str, list[int]]] = {}
    for pack in packs:  # one pack's sessions in memory at a time
        sessions = load_sessions(PACKS / pack)
        for name, (image, decode, prompt) in images.items():
            if not decode:
                continue
            batch = processor(images=[image], text=prompt, return_tensors="pt", add_special_tokens=False)
            inputs = {key: value.numpy() for key, value in batch.items()}
            features = encode_page(sessions, inputs["pixel_values"], inputs["image_sizes"], inputs["content_sizes"])
            # One more than asked: the last token of the limit is the forced </s>, not the model's choice.
            decoded = greedy(sessions, features, inputs["input_ids"], args.tokens + 1, rule=PUBLISHED)
            new = decoded.ids[inputs["input_ids"].shape[1]:]
            by_pack.setdefault(name, {})[pack] = new[: args.tokens] if len(new) > args.tokens else new
            print(pack, name, len(by_pack[name][pack]), flush=True)
        del sessions
    for name, (image, decode, prompt) in images.items():
        batch = processor(images=[image], text=prompt, return_tensors="pt", add_special_tokens=False)
        inputs = {key: value.numpy() for key, value in batch.items()}
        height, width = (int(v) for v in inputs["image_sizes"][0])
        content_height, content_width = (int(v) for v in inputs["content_sizes"][0])
        np.asarray(image, dtype=np.uint8).tofile(args.out / f"{name}.rgb")
        inputs["pixel_values"].astype(np.float32).tofile(args.out / f"{name}.pixel_values.f32")
        position_weights(height // 16, content_height).tofile(args.out / f"{name}.pos_wy.f32")
        position_weights(width // 16, content_width).tofile(args.out / f"{name}.pos_wx.f32")
        ids_by_pack = by_pack.get(name, {})
        case = {
            "name": name, "width": image.width, "height": image.height, "image_size": [height, width],
            "content_size": [content_height, content_width], "prompt": prompt,
            "input_ids": inputs["input_ids"][0].tolist(), "source": sources.get(name),
            "pixel_sha256": hashlib.sha256(np.asarray(image, dtype=np.uint8).tobytes()).hexdigest(),
            "pack": packs[0] if packs else None, "new_ids": ids_by_pack.get(packs[0]) if packs else None,
            "new_ids_by_pack": ids_by_pack,
        }
        if case["new_ids"] is not None:
            case["text"] = processor.batch_decode([inputs["input_ids"][0].tolist() + case["new_ids"]],
                                                  skip_special_tokens=False)[0]
        cases.append(case)
        print(name, case["image_size"], case["content_size"], None if case["new_ids"] is None else len(case["new_ids"]),
              flush=True)
        (args.out / "cases.json").write_text(json.dumps(cases, ensure_ascii=False), "utf-8")


if __name__ == "__main__":
    main()
