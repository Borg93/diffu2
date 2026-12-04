# diffu-curate

Curating real archive scans with machine-made labels (the pools) into training sets. A pool is a folder of volumes of
ALTO files an old pipeline wrote (YOLO regions and lines, TrOCR), beside a folder of their scans; this machine's two
are named in `diffu_curate.settings` (`svea`, `andraarkiv`) and moved by `DIFFU_CURATE_*`.

Every scan of a pool is a row of one Lance table that checks add their scores to. A check scores; it drops nothing. A
training set is selected from the scores afterwards, so a threshold is set, and reset, without scoring again.

    diffu-curate features --pool svea --table runs/htr/curate/scans.lance --workers 24
    diffu-curate features --pool andraarkiv --table runs/htr/curate/scans.lance --workers 24
    diffu-curate calibration --pool andraarkiv --out runs/htr/curate/calibration_andraarkiv
    diffu-curate sample --pool svea --scans 34000 --out /mnt/scratch/gabriel/htr/svea_pilot
    diffu-curate export recipe.json /mnt/scratch/gabriel/htr/sets/pool_v2_agree

- `features`: what a scan's ALTO file alone says (who wrote it, the page's confidence, regions, lines, characters,
  line heights and density, lines with far less or more text than the page's usual for their width, the outlines'
  cover, repeated lines and words). Resumable by volume. Blind to writing the old pipeline did not find.
- `export`: a training set from its recipe, a JSON file: `{"table": "runs/htr/curate/train_pages.lance", "tag":
  "built-22nov", "filter": "`set` = 'pool_v2' AND read_disagreement < 0.10", "seed": 0, "size": 100000}`. The pages
  of the tagged version that pass the filter, the size drawn of them by the seed (a larger size keeps a smaller one's
  pages), written as the `pages.jsonl` a trainer reads, with `pages.meta.jsonl` and `recipe.json` (the recipe, the
  version, the counts). `answer` names the column a sample is answered with (`target` by default). The page images
  are the files the table points at. A folder holds one set; a filter that keeps nothing is an error.
- `calibration`: on the ground-truth scans a pool also holds and the old pipeline labelled, old lines matched to true
  ones: per line its error, per scan the lines missed and astray and the outlines' cover of each other
  (`scans.lance`, `pages.lance`, `lines.lance`). These scans are easier than a pool at large.
- `sample`: a random sample staged as `diffu-reader-set --xml` reads a ground truth, every volume the ground truth is
  in left out. Build the set with `--split-from-gt-test-lists`: the trainers refuse a real set without a split.

State, findings and the backlog: docs/HTR_RUNS.md.
