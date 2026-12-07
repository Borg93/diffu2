"""A reference-drawn caption in the forms MOSS-Image draws from and trains on.

The page pipeline captions a crop drawn from a reference image as an image-edit record
(``diffu_page.captions.restyle``): the paragraph takes the hand, ink and paper "of <ref_image_0>" and every handwritten
line row is written "in the reference's hand". In the plain form that is all the caption says of the look; in the
described form (the style pairs') it also names the reference's measured hand, ink and paper: the opening's clause
after the citation (slant, pen, letters and spacing, the ink and paper by name and hex), the scan's greyscale, the ink
of the handwriting and of every line and fragment row, the paper row's colour and hex. MOSS's prompt has no image
token, so:

- :func:`with_sample`: the citations name "the sample image", for a drawing with the reference image beside the prompt;
- :func:`without_sample`: the citations dropped and every other word kept, for a drawing from the prompt alone;
- :func:`without_look`: a described caption's look words dropped: exactly the plain caption of the same crop, so the
  look of a drawing from it must come from the sample image; given the sample form's paper row
  (:data:`SAMPLE_PAPER_ROW`), exactly its sample-form caption (``ReferenceCaption.SAMPLE``), whose paper row cites the
  reference's paper too.

A caption that cites no reference (a page drawn in a named style) is left as it is by the first two.
:func:`sample_layout_prompt` compiles a caption in the form for a drawing with or without the sample image as MOSS's
Layout prompt, as the page pipeline's ``MossLayoutPromptStep`` compiles a crop and a page pair is trained on.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence

from diffu_moss.layout_prompt import layout_prompt

CITATIONS = (  # how a caption cites its reference image, and the words that name the sample image instead
    # after the archive a named caption names (the page pairs' look and plain forms): dropped with its comma
    (", in the hand, ink and paper of <ref_image_0>", ", in the hand, ink and paper of the sample image"),
    (" in the hand, ink and paper of <ref_image_0>", " in the hand, ink and paper of the sample image"),
    (" in the reference's hand", " in the sample image's hand"),
    # the sample form's paper row (SAMPLE_PAPER_ROW): last, once the openings that end alike are named
    (" of <ref_image_0>", " of the sample image"),
)
DESCRIBED_OPENING = re.compile(
    r"^(?P<lead>Create a flat, evenly lit )(?:greyscale )?(?P<page>archival scan of a new [^<]+? in the hand, ink and "
    r"paper of <ref_image_0>): [^.]+\.(?P<paper> The paper <paper_1>)"
)
DESCRIBED_INK_OPENING = re.compile(r"(?P<lines> carries \d+ lines of cursive handwriting) in [a-z -]+? ink")
DESCRIBED_PAPER_ROW = re.compile(
    r"Aged [a-z -]+ paper \(#[0-9A-Fa-f]{6}\) of a bound archival volume(?:, in a greyscale scan)?\."
)
DESCRIBED_INK_LINE = re.compile(r", [a-z -]*cursive in the reference's hand, in [a-z -]+ ink\.$")
DESCRIBED_INK_FRAGMENT = re.compile(r"handwritten line in [a-z -]+ ink, cut off")
PLAIN_PAPER_ROW = "Aged paper of a bound archival volume."
SAMPLE_PAPER_ROW = "The paper of <ref_image_0>."  # the sample form's: no word of its look, its paper the reference's
PLAIN_INK_LINE = ", cursive script in the reference's hand and ink."
PLAIN_INK_FRAGMENT = "handwritten line, cut off"


CROP_BOUND = (  # a sample prompt's words for the hand, and the words that bind it to the region crops instead
    (
        " in the hand, ink and paper of the sample image",
        " on the paper of the sample image, each block of lines in the hand and ink of the handwriting sample laid"
        " over it",
    ),
    (" in the sample image's hand and ink", " in the hand and ink of the handwriting sample laid over its block"),
    (" in the sample image's hand", " in the hand of the handwriting sample laid over its block"),
)
CROP_ROW = "A handwriting sample for the lines of this box: its hand and ink, not its paper."


def crop_bound_prompt(prompt: str, boxes: Sequence[tuple[int, int, int, int]]) -> str:
    """The compiled Layout ``prompt`` of a drawing with a sample image, bound in words to its region crops lying at
    ``boxes`` (each ``y0, x0, y1, x1`` px from the canvas's centre, as the prompt's own): the summary and every line
    that named the sample image's hand name the handwriting sample laid over the line's block (:data:`CROP_BOUND`),
    the paper stays the sample image's, and each crop is a row of its own at its box (:data:`CROP_ROW`), as an
    image-editing prompt names a reference's region and where it goes.

    Raises:
        ValueError: If ``prompt`` names no sample image's hand (a form drawn without one), or ``boxes`` is empty.
    """
    if not boxes:
        raise ValueError("a prompt is bound to its region crops: give their boxes")
    layout = json.loads(prompt)
    captions = [layout["summary"], *layout["items"]]
    before = [row["caption"] for row in captions]
    for row in captions:
        for named, bound in CROP_BOUND:
            row["caption"] = row["caption"].replace(named, bound)
    if before == [row["caption"] for row in captions]:
        raise ValueError("the prompt names no sample image's hand to bind to the region crops")
    layout["items"] += [{"label": "object", "caption": CROP_ROW, "bbox": list(box)} for box in boxes]
    return json.dumps(layout, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def with_sample(caption: str) -> str:
    """``caption`` for a drawing with its reference image beside the prompt: its citations name the sample image."""
    for cited, named in CITATIONS:
        caption = caption.replace(cited, named)
    return caption


def without_sample(caption: str) -> str:
    """``caption`` for a drawing from the prompt alone: its citations of the reference dropped, their words kept."""
    for cited, _ in CITATIONS:
        caption = caption.replace(cited, "")
    return caption


def sample_layout_prompt(caption: str, texts: Mapping[str, str], size: tuple[int, int], *, sample: bool) -> str:
    """``caption`` as MOSS's Layout prompt (:func:`diffu_moss.layout_prompt.layout_prompt`: each line of ``texts`` by
    its row id, on a canvas of ``size`` (width, height) px), its citations naming the sample image when the drawing is
    given it (``sample``) and dropped when not.

    Raises:
        ValueError: If the caption has no layout list, or a line's row does not quote its text.
    """
    return layout_prompt(with_sample(caption) if sample else without_sample(caption), texts, size)


def without_look(caption: str, *, paper_row: str = PLAIN_PAPER_ROW) -> str:
    """A described reference caption (the style pairs' form) with its look words dropped: the plain caption of the same
    crop, its text, layout and citations unchanged; with ``paper_row`` its paper row's description that one (the sample
    form's, :data:`SAMPLE_PAPER_ROW`).

    Raises:
        ValueError: If the caption is not a described reference caption: its opening describes no look, or its
            handwriting's ink or its paper row is not in the described form.
    """
    start = caption.find(" [{")
    if start < 0:
        raise ValueError(f"no layout list in caption: {caption[:120]!r}")
    paragraph, rows = caption[:start], json.loads(caption[start + 1 :])
    paragraph, opened = DESCRIBED_OPENING.subn(r"\g<lead>\g<page>.\g<paper>", paragraph)
    if not opened:
        raise ValueError(f"the caption's opening describes no look to drop: {caption[:160]!r}")
    paragraph, inked = DESCRIBED_INK_OPENING.subn(r"\g<lines>", paragraph)
    papers = [row for row in rows if row["id"] == "paper_1" and DESCRIBED_PAPER_ROW.fullmatch(row["desc"])]
    if inked != 1 or len(papers) != 1:
        raise ValueError(f"the caption's handwriting ink or paper row is not described: {caption[:160]!r}")
    for row in rows:
        if row is papers[0]:
            row["desc"] = paper_row
        else:
            row["desc"] = DESCRIBED_INK_FRAGMENT.sub(
                PLAIN_INK_FRAGMENT, DESCRIBED_INK_LINE.sub(PLAIN_INK_LINE, row["desc"])
            )
    return f"{paragraph} {json.dumps(rows, ensure_ascii=False)}"
