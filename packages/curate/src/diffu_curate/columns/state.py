"""Where each column asked for stands, read from the tables themselves (CURATION, "Columns asked for").

WANTED is the list agreed with Gabriel on 17 Nov: a line a column of the one dataset every training set is filtered
from. For each, how many pool scans hold a value in scans.lance; a column the table does not have is "missing".
Add a line here the day a column is asked for; the ledger's table is this step's output.

    uv run diffu-curate columns state
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import lance

WANTED = {  # column of scans.lance: (what it says, what makes it)
    "page_confidence": ("the old pipeline's confidence", "diffu-curate features"),
    "polygon_cover": ("statistics of the old labels (lines, digits, cover ...)", "diffu-curate features"),
    "gutter_score": ("the small gutter network's opening score", "diffu-curate gutter"),
    "saturation": ("greyscale microfilm (near 0) or colour scan", "diffu-curate columns embed (E40), with the vectors"),
    "vl_caption": ("the VL model's caption", "diffu-curate columns vl-describe (a sample: too slow for every scan)"),
    "vl_kind": ("the VL model's kind of scan", "diffu-curate columns vl-describe, then a head for every scan"),
    "vl_writing_layout": ("table or running text, by the VL model", "diffu-curate columns vl-ask"),
    "is_table": (
        "table or running text for every scan, by a head",
        "diffu-curate columns heads apply (E40), with table_p",
    ),
    "kind": ("the kind of scan for every scan, by a head", "diffu-curate columns heads apply (E40), with kind_p"),
    "layout": (
        "opening, single page ... for every scan, by a head",
        "diffu-curate columns heads apply (E40), with layout_p",
    ),
    "cut_class": (
        "the hand marks' class for every scan, by a head on the patch vectors",
        "diffu-curate columns heads apply (E40), with cut_p",
    ),
    "language": (
        "the language of the scan's text (the old label's, by lingua), with language_p",
        "diffu-curate columns language (E64)",
    ),
    "colour": ("a colour scan or greyscale microfilm", "diffu-curate columns heads apply (E40), from saturation"),
    "vl_turned": ("turned writing, by the VL model", "diffu-curate columns vl-ask"),
    "turned": (
        "a page of the scan is turned (the orientation network, above 0.9); scans whose pages are in a built set",
        "diffu-curate columns orientation, columns page-checks (E58)",
    ),
    "mark": ("the class marked by hand (cut, no_cut, single, not_a_page, odd)", "diffu-curate columns marks"),
    "head_cut": (
        "the hand marks' class by the head on Qwen's vectors (described scans only)",
        "diffu-curate columns cut-head",
    ),
    "fold_x": ("where the fold is", "diffu-curate columns folds, joined by columns marks; for every scan after E40"),
    "fold_found": ("whether a fold line was found", "diffu-curate columns folds, joined by columns marks"),
    "cluster": (
        "the cluster on the first map of 14,985 scans (50 clusters on Qwen's vectors)",
        "prototypes/scalar_hirank.py (E25); diffu-curate columns marks",
    ),
    "pool_cluster_name": (
        "the scan's cluster of 64 (k-means on pca) and its name (with pool_cluster)",
        "diffu-curate columns clusters (E65)",
    ),
    "covered": (
        "writing layer: the share of the writing that lies under a label (with written, labelled, filled)",
        "diffu-curate writing (E61)",
    ),
    "jev_page": (
        "Jev's mean score of the scan's lines (with jev_low, jev_worst, jev_lines); the scans scored so far",
        "diffu-htr-train jev, diffu-curate columns jev (E62)",
    ),
    "read_disagreement": (
        "our reader against the old label, the scan's pages together (with pages_read, read_looped); scans read so far",
        "runs/htr/verify/parse_vllm_pool_read.py, diffu-curate columns page-checks (E59)",
    ),
    "dinov3": (
        "DINOv3's vector of the scan (2,048 numbers, 16-bit)",
        "diffu-curate columns embed, joined by columns vectors (E40)",
    ),
    "tipsv2": (
        "TIPSv2's vector of the scan (2,048 numbers, 16-bit)",
        "diffu-curate columns embed, joined by columns vectors (E40)",
    ),
    "qwen8b": ("Qwen3-VL-Embedding 8B's vector", "scan_embeddings.lance holds 130,733"),
    "pca": (
        "the first 64 principal components of the two models' vectors (82 % of the variance), 16-bit",
        "diffu-curate columns heads apply (E40), heads/pca.npz",
    ),
}


def column_state(scans: Path) -> Iterator[str]:
    """The ledger's table, a Markdown line at a time: each column of :data:`WANTED`, what it says, how many pool scans of
    the table at ``scans`` hold a value (or that the table lacks it) and what makes it."""
    table = lance.dataset(str(scans))
    held = set(table.schema.names)
    pool = table.count_rows("pool != 'gt'")
    yield f"| Column | What it says | Pool scans with a value (of {pool:,}) | Made by |\n|---|---|---|---|"
    for column, (what, by) in WANTED.items():
        state = f"{table.count_rows(f"pool != 'gt' AND {column} IS NOT NULL"):,}" if column in held else "**missing**"
        yield f"| `{column}` | {what} | {state} | {by} |"
