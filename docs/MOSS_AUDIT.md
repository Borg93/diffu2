# MOSS-Image: the audit of 11 November 2026 (summary)

Why run B's pages took the sample page's look and not its handwriting. The findings that still stand are below; the
full audit (every probe, its tables and the plan of the day) is in git history: `git show e9879da:docs/MOSS_AUDIT.md`.
What followed is in [MOSS_RUNS.md](MOSS_RUNS.md): the sibling pilot's `above` arm from Base became the sample-above
model.

In plain words: the scribe was handed a sample page and copied its paper and ink, but wrote in his own tidy hand. He
glanced at the sample only while the page was nearly all noise, and his lessons barely paid him for reading its
letters.

All measurements on B's step 7,000 EMA, on 24 held-out pairs of 15 volumes, unless another model is named.

- **One fault, fixed** (`c824264`): a cache built without `--limit` tied each pair's prompt form to its kind, so B never
  saw a whole page with the sample alone, a window without a sample, or a look change on a whole page. It skewed B but
  is not why the hand failed: the Spark's pilots were free of it and failed too. `moss/check_mix.py` checks a cache.
- **The training maths is MOSS-Image's own** (checked against KohakuMossTrainer and the report): the noisy page
  `(1 - sigma) * page + sigma * noise`, the velocity target `noise - page`, an unweighted mean squared error, MOSS's
  noise draw (median 0.78), the sample's tokens clean (timestep 0) and without loss.
- **B reads only the sample's tone, at high noise.** The flow-matching error with another volume's sample, the own
  sample blurred, or none, changes by under 0.2 % below sigma 0.85; at 0.95 another volume's sample of the other kind
  (colour or grey) costs +1.94 %, of the same kind +0.50 %, none +0.61 %. Sampling spends 24 of its 50 steps above
  0.85, so the look is set there.
- **Attention to the sample is a sliver**: 0.29 % of the drawn tokens' attention at sigma 0.95, 0.11 % at 0.8, 0.07 % at
  0.5, though the sample is ~45 % of the tokens; 8-10 % of that sliver falls within one cell of the token's own place.
- **Why the same place**: MOSS-Image lays a reference over the image (each reference token at the (row, column) of the
  page token under it, one step along a fourth rotary axis that turns only 2 of 64 phase pairs by over half a radian),
  as suits an image to edit. A sample page holds other lines there.
- **Knowing the hand is worth little in the loss**: a scribe's adapter that carries his hand lowers the error on his
  lines by 4.53 % at sigma 0.95, 2.24 % at 0.85 and under 1.2 % below 0.7; one that does not carry it, nothing.
- **Base copies a reference; B unlearned reading it.** The page's own upper lines given as the reference, in place,
  lower Base's error on them by 18.9 % at sigma 0.95 and 6.7 % at 0.5, and a sample page laid over the page raises its
  error by 39-50 %. B, trained with the sample over the page, gains at most 1.1-1.4 % from the very lines it draws:
  learning not to copy, it stopped reading.
- **The path can carry strokes when the lesson pays**: a Spark pilot taught with the same hand changes on page and
  sample loses 3.08 % at sigma 0.95 when its sample is blurred (B: 0.86 %).

What this led to: a sample certainly by the same scribe (the sibling window) and a place for it where reading is not
copying the wrong lines (above the page). On windows that made the hand follow; on whole pages it still does not
(MOSS_RUNS.md, "What works and what does not").
