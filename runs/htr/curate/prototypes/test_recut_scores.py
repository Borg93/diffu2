"""The five readers on the test pages as they were cut (between the labelled lines) and cut at the fold (CURATION E85).

    uv run --with rapidfuzz python runs/htr/curate/prototypes/test_recut_scores.py

Scored as ``finetune_readers_compared.py`` scores: NFC, the ends trimmed, edits summed over the truth's characters.
Left out of both sides: the scan written across its fold (not among the re-cut pages), the sheet cut in two, the two
pages whose truth is partial. A page whose image is the same file in both builds should be read the same by the same
checkpoint: the last column counts those, and says whether the checkpoint named for a reader is the one that read
before.
"""

import hashlib
import json
import unicodedata
from pathlib import Path

from rapidfuzz.distance import Levenshtein

READS = Path("runs/htr/nemotron_parse")
OLD_SET, NEW_SET = "data/htr/nemotron_parse_pages", "data/htr/nemotron_parse_pages_foldcut200"
READERS = {  # name: its reading of the pages as cut before, and of the pages cut at the fold
    "none": ("test_read_norepeat10", "test_read_foldcut_none"),
    "oldlabels": ("test_read_trusted_norepeat10", "test_read_foldcut_oldlabels"),
    "selftrain": ("test_read_selftrain2_norepeat10", "test_read_foldcut_selftrain"),
    "E76": ("test_read_trusted2_norepeat10", "test_read_foldcut_e76"),
    "E77": ("test_read_selftrain_nvidia_norepeat10", "test_read_foldcut_e77"),
}
LEFT_OUT = {"e6e45ddcae8c_right", "4c7c6e97ab16_left", "b071d8c1718e_right"}  # two partial truths, a sheet cut in two


def lines(path: Path | str) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8").read().split("\n") if line.strip()]


def images(stem: str) -> dict[str, str]:
    """Each test page's image file, by the page's id."""
    rows, metas = lines(f"{stem}.test.jsonl"), lines(f"{stem}.test.meta.jsonl")
    return {meta["id"]: row["images"][0] for row, meta in zip(rows, metas, strict=True)}


def scored(folder: str) -> dict[str, tuple[int, int, str]]:
    """A reading's edits, the truth's characters and the reading itself, by page."""
    out = {}
    for page in lines(READS / folder / "pages.jsonl"):
        truth, read = (unicodedata.normalize("NFC", page[key]).strip() for key in ("text", "prediction"))
        out[page["id"]] = (Levenshtein.distance(truth, read), len(truth), read)
    return out


def cer(pages: dict[str, tuple[int, int, str]], ids: list[str]) -> str:
    chars = sum(pages[i][1] for i in ids)
    return f"{100 * sum(pages[i][0] for i in ids) / chars:5.2f}" if chars else "  -  "


def digest(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main() -> None:
    old_images, new_images = images(OLD_SET), images(NEW_SET)
    ids = sorted(set(new_images) - LEFT_OUT)
    same = [i for i in ids if digest(old_images[i]) == digest(new_images[i])]
    moved = [i for i in ids if i not in set(same)]
    print(
        f"{len(ids)} pages scored; {len(moved)} whose image changed with the cut, {len(same)} whose image is the same file\n"
    )
    print("pooled CER, %      all pages         image changed     image the same    same image read the same")
    print("reader           before  fold      before  fold      before  fold")
    biggest: list[tuple[int, str, str, int, int, int]] = []
    for name, (old_folder, new_folder) in READERS.items():
        old = scored(old_folder)
        if not (READS / new_folder / "pages.jsonl").exists():
            print(
                f"{name:14s}   {cer(old, ids)}   -        {cer(old, moved)}   -        {cer(old, same)}   -        not read yet"
            )
            continue
        new = scored(new_folder)
        if missing := [i for i in ids if i not in new]:
            print(f"{name:14s}   {len(missing)} pages not read at the fold: {missing[:4]}")
            continue
        equal = sum(old[i][2] == new[i][2] for i in same)
        print(
            f"{name:14s}   {cer(old, ids)}  {cer(new, ids)}     {cer(old, moved)}  {cer(new, moved)}     "
            f"{cer(old, same)}  {cer(new, same)}     {equal} of {len(same)}"
        )
        biggest += [(new[i][0] - old[i][0], name, i, old[i][0], new[i][0], new[i][1]) for i in moved]
    if biggest:
        print("\nthe pages that moved most (edits before, at the fold, the truth's characters at the fold):")
        for change, name, i, before, after, chars in sorted(biggest, key=lambda row: -abs(row[0]))[:25]:
            print(f"  {change:+6d}  {name:10s} {i:22s} {before:5d} -> {after:5d} of {chars}")


if __name__ == "__main__":
    main()
