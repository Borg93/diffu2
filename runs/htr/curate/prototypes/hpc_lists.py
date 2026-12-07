"""The pretraining set cut into tiers to copy to another machine: a file list and the label files a tier.

``diffu-curate export`` first writes the recipe's whole set into ``SET`` (``pages.jsonl``, ``pages.meta.jsonl``). Here
its pages are put in the export's own draw order (the hash of the seed and the page's id), so the first tier is the
set an export of that size would draw and every larger set holds the smaller ones. A tier gets

- ``<tier>.files``: its page images, relative to ``ROOT``, for ``rsync --files-from``;
- ``<tier>/pages.jsonl`` and ``<tier>/pages.meta.jsonl``: its samples, in the set's order, image paths as they are here.

``tiers.tsv`` holds each tier's pages and bytes.

    RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 uv run python runs/htr/curate/prototypes/hpc_lists.py SET OUT ROOT 500000 500000
"""

import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def rank(seed: int, page: str) -> bytes:
    """The draw's order, as ``diffu_curate.export`` ranks a page."""
    return hashlib.sha256(f"{seed}:{page}".encode()).digest()


def lines(path: Path) -> list[str]:
    return [line for line in path.read_text(encoding="utf-8").split("\n") if line]


def main() -> None:
    made, out, root = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3].rstrip("/") + "/"
    sizes = [int(size) for size in sys.argv[4:]]
    if (out / "tiers.tsv").exists():
        raise FileExistsError(f"{out} holds tiers already: give a new folder")
    seed = json.loads((made / "recipe.json").read_text(encoding="utf-8"))["recipe"]["seed"]
    metas, samples = lines(made / "pages.meta.jsonl"), lines(made / "pages.jsonl")
    if len(metas) != len(samples):
        raise ValueError(f"{len(metas)} metas and {len(samples)} samples in {made}")
    ids = [json.loads(meta)["id"] for meta in metas]
    images = [json.loads(sample)["images"][0] for sample in samples]
    outside = [image for image in images if not image.startswith(root)]
    if outside:
        raise ValueError(f"{len(outside)} images are not under {root}: {outside[0]}")
    order = sorted(range(len(ids)), key=lambda at: rank(seed, ids[at]))
    bounds, names = [0], []
    for size in sizes:
        bounds.append(min(bounds[-1] + size, len(ids)))
        names.append(f"tier{len(names) + 1}_{size // 1000}k")
    bounds.append(len(ids))
    names.append(f"tier{len(names) + 1}_rest")
    tier = [0] * len(ids)
    for number in range(len(names)):
        for at in order[bounds[number] : bounds[number + 1]]:
            tier[at] = number
    with ThreadPoolExecutor(32) as pool:
        weights = list(pool.map(os.path.getsize, images, chunksize=2000))
    out.mkdir(parents=True, exist_ok=True)
    rows = ["tier\tpages\tgigabytes\tpages so far\tgigabytes so far"]
    pages_so_far = bytes_so_far = 0
    for number, name in enumerate(names):
        (out / name).mkdir()
        mine = [at for at in range(len(ids)) if tier[at] == number]
        (out / f"{name}.files").write_text("".join(images[at][len(root) :] + "\n" for at in mine), encoding="utf-8")
        (out / name / "pages.jsonl").write_text("".join(samples[at] + "\n" for at in mine), encoding="utf-8")
        (out / name / "pages.meta.jsonl").write_text("".join(metas[at] + "\n" for at in mine), encoding="utf-8")
        weight = sum(weights[at] for at in mine)
        pages_so_far, bytes_so_far = pages_so_far + len(mine), bytes_so_far + weight
        rows.append(f"{name}\t{len(mine)}\t{weight / 1e9:.1f}\t{pages_so_far}\t{bytes_so_far / 1e9:.1f}")
        print(rows[-1], flush=True)
    (out / "tiers.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
