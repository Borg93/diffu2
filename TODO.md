# TODO

What is known to be wrong or unfinished. Remove an item when it is done; the commit that does it says so. Everything
done before, with its measurements, is in git history (`git log -p -- TODO.md`).

## Direction

- **The product**: millions of synthetic whole pages with their ALTO/PAGE, to train a page-reading VLM end to end
  (our page reader, a fine-tuned **Nemotron 3.5 Parse**: [docs/SERVING.md](docs/SERVING.md)). Any template (a PAGE/ALTO
  file or a box layout) x any text x any look and hand (a sample page, or a hand's LoRA), each chosen independently and
  aimed at what the reader reads badly.
- **MOSS-Image is the model** (Apache-2.0; our own implementation and training). The prize: a MOSS-Image fine-tune
  that draws any template in the look and hand of a sample page, judged by eye beside the real scans (realism and the
  sample's hand first; CER is information only).
- **Where it stands** ([docs/MOSS_RUNS.md](docs/MOSS_RUNS.md), "What works and what does not"): the sample-above model
  (`Gabriel/diffu-moss-above`, 2 MP) writes the layout and text as given and takes the paper, the kind of scan and the
  pen's weight from the sample; the letter forms follow on windows and not on whole pages.

## The model: the hand and the ink

State and evidence: [docs/MOSS_RUNS.md](docs/MOSS_RUNS.md), "What works and what does not". Owner's rule for every
test: 48 held-out items or more, a different other scribe each, scored and looked at. Leonardo's hours end 30 Dec 2026.

- [ ] **Whole pages do not take the sample's hand** (windows do: 38 of 48 unaided by strokes, 16 of 16 with the
      sample's influence at 2; whole pages +0.070, 15 of 24). Failed so far: crops per region (three arms), pages drawn
      in bands, sibling-only training, `--sigma-shift 1/3`, a cheap RLVR pilot. Next: whole pages at sample scale 2
      (queued 12 Dec); then the untried trainings in MOSS_RUNS (sample dropped part of the time, from another page,
      winner-and-loser pairs, writer-ID supervision); then the page in one pass and each region redrawn at writing scale.
- [ ] **Regions of one page in different hands (owner's design, 21 and 30 Nov):** a crop per region is not read on
      whole pages, and two-hands pages come out in one hand. Needs a training that makes crops read first, and training
      pairs whose regions differ in hand (no real page gives them).
- [ ] **RL as the papers do it (owner, 11 Dec):** the cheap form (one gradient pass through a rank-16 adapter) learnt
      nothing. Left, on Leonardo: the gradient through several drawing steps or more of the weights, over thousands of
      steps, after a training that makes the sample read.
- [ ] A faint sample's ink is beyond the model: from the 1687 sample (L 48.7) it draws L 17-21 at every guidance that
      writes; no student can follow it, the model itself has to learn it.
- [ ] Caption dropout to the empty prompt (2,000 steps): lighter ink on held-out pages, darker on the Space's templates;
      not adopted. Open: why the two tests differ (held-out pages with another document's sample would tell).
- [ ] Six of the 30 template jobs (dense registers and tables) are refused: their prompts pass the text encoder's 4,096
      tokens.
- [ ] On the Space's path lines flagged printed are written by hand and the short ruled lines under them left out.
- [ ] A blind realism rating of real and drawn pages mixed, with the sample-above model's pages, more raters and
      several seeds a page (the first, 27 Oct, picked the real scan in 12 of 12 sets); what gives the scans away
      decides what to train next.
- [ ] Drawn ink on the real page's paper (scratchpad `paper/paper_composite.py`), and writing no label asks for
      (scratchpad `hand/unlabelled_words.py`): each as a stage after drawing, checked in a blind test.
- [ ] **Idea from the HTR side (25 Nov; for the MOSS session to judge): RL with our page reader as the reward.** The
      reader (Nemotron Parse) reads a drawn page back; reward its character accuracy against the asked text, plus a
      realism term against reward hacking. First step needs no training: score a few hundred drawn pages and check the
      score orders them as the eye does. Risk: writing the reader likes rather than the archive's (related work: "Read
      It Back" 2607.11886, TDM-R1 2603.07700).

## Distillation

- [ ] **The fast mode in the Space (owner, 21 and 24 Nov: our own student, not a published LoRA).** Student i (8 steps)
      is the Space's fast mode since 23 Nov; student j (4 steps, step 600) is the cleanest (218 of 219 lines, no struck
      line, our ink's strength, varied seeds). Next: j as the fast mode, or beside i if the Space's 1 GB of storage
      holds both; then whether gradients through all 4 steps (fewer tokens a page, or 80 GB cards) do better.

## MOSS-Image drawing

- [ ] A converter of `train_log.jsonl` to TensorBoard for model cards lives in the scratch queue
      (`hf_publish/to_tensorboard.py`); into the repo, now that a second model is published.
- [ ] A content-mix model drawn without a sample should be prompted in its generic form (nothing named); diffu-generate
      has no option for the generic form yet.
- [ ] A legible model draws a window only from a sample given with its line boxes; `diffu-generate --reference` gives
      none (whole pages need none), and the SGLang plugin takes a sample sized already.
- [ ] The four hand adapters (`Gabriel/diffu-moss-hand-*`) drawn through `--lora` on a GPU, fused and not, beside the
      pages their merged DiTs drew; then a presets file of the MOSS hands (`--styles`), and an adapter in the studio.
- [ ] KohakuMossTrainer's glue still lives in the scratchpad, and the sample-above set's builders (`sibling_pairs.py`,
      `sibling_cache.py`) with the runs on the cluster.
- [ ] A sample-page input in the studio for a model trained with references.
- [ ] Drawing checks `--reference-caption` against the form a model trained on, once training records it.

## Inference speed

- [ ] The demo Space's blocks compiled ahead of time (1.5x a pass; live fast page 14-15 s against 23 s eager). To do: a
      guided page live, and re-set the GPU seconds the Space asks for (`SECONDS_PER_PASS_KILOTOKEN`) to the compiled
      speed.
- [ ] Choose the attention kernel (`sdpa_kernel`: cuDNN, flash) and measure it with a sample on the page: attention is
      about 35-45 % of a compiled pass at our 10-16k tokens. Exact, no fidelity cost.
- [ ] The step cache with warm-up steps and a cap on skips in a row (as Cache-DiT's 4 and 3), thresholds 0.05-0.24,
      on the compiled package; UniPC in 16 steps and the first-block cache each saved 44-47 % on two pages and one
      seed: more pages and seeds before either becomes a default. TaylorSeer and MagCache are not measured.
- [ ] `torch.compile`/AOTInductor with `emulate_precision_casts=True`: may bring a compiled page closer to the eager one.
- [ ] MXFP8 (2.41x compiled, lighter ink, some letter forms changed): its scale rounds down (amax/scale in [256, 512)
      while E4M3 stops at 448, clipping up to 12.5 %): try rounding up (RCEIL), re-measure with a sample on the page and
      judge against bf16 compiled; its AOTInductor package fails at run time (PyTorch's `isIntList()` assert).
- [ ] Guided cond and uncond passes as one batch-2 call: fewer weight reads a step.
- [ ] `diffu-generate` has no flags for `precision`, `sampler`, `cache` or `aoti_package` (draw settings only).
- [ ] Qwen3.5's linear-attention layers run in transformers' reference code (`causal-conv1d` and
      `flash-linear-attention` are not installed), which slows caching and drawing.

## Scaling (waiting: no scaling work until testing on one machine is done)

- [ ] Profile on the cluster's Blackwell GPUs (Morgan, `~/diffu_queue/morgan_test.tar.gz`): bf16 against MXFP8 +
      compiled blocks, actors per card; then NVFP4 and fused QKV projections.
- [ ] A crop is drawn one per call and one actor does everything in turn: batch same-size crops, and split the work into
      stages with their own resources (encode, denoise, read-back, labels and sink); the line repair as such a stage.
- [ ] `diffu-run` writes ALTO and PAGE only: the page readers' formats come from `diffu-reader-set --xml` on its export.
- [ ] The runner's draw test should call `run()`; its direct imports (numpy, pillow) declared.

## The readers (dmlpai01)

The line-reader runs against the Swedish Lion TrOCR (MiniCPM-OCR, Jev, the DSpark draft; 4 to 11 Nov) and the
whole-page reader comparison (Unlimited-OCR 2, LightOnOCR-3, Nemotron 3.5 Parse; 13 to 14 Nov) are done: results in
[docs/HTR_RUNS.md](docs/HTR_RUNS.md). What is open for the readers and the curation is the one list in
[docs/CURATION.md](docs/CURATION.md), "Start here".

## Pages, templates and labels

- [ ] A run-file builder: page jobs written from templates (a catalogue of GT pages by kind: tables, columns, margin
      notes, headings) or generated box layouts, a text corpus and sample pages, in shards of tens of thousands of lines.
- [ ] Page jobs given as an inline layout or keeping their own text are checked on CPU only: draw each combination on a
      GPU and look at the pages beside a template's.
- [ ] New text goes into the running-text lines only: a template's table cells, margin notes and headings keep their
      own (a layout gives each of its lines its text), and text left over when the lines run out is dropped silently;
      return it, so a document continues on its next page.
- [ ] Text: new period Swedish text (the GT holds ~52 M characters; a million pages would reuse each ~17 times): an
      open model prompted with a few real excerpts of the collection first, judged by character 3-gram divergence
      against held-out real text (the floor: two real volumes of one collection).
- [ ] Tables and forms in training data: `build_crops` leaves table cells out; it needs ruled lines found on the scans
      (the GT has no SeparatorRegions) and a filter for the 135 of 249 tables whose cells overlap.
- [ ] Printed and mixed pages: printed GT pages and templates; printed lines read back by a printed-text OCR (the
      handwriting TrOCR reads a well-drawn letterhead at CER 0.71-0.80), and no unclear tag on lines too short to read.
- [ ] An opening's two pages both take the job's text from its start, so the right page repeats the left's first words.
- [ ] Openings whose lines or tables cross the fold (~1 %) are cut inside a page, and the 1,176 wide scans whose lines
      leave no gutter are refused: a fold check on the scan would place the cut.
- [ ] Marking from the scan: an opening's two page jobs mark it twice; wrong rules on plain pages; fraktur and
      typewriting under 0.9; HTR ground truth that labels printed headings as handwriting.
- [ ] Narrow columns get no crops (under the 640 px minimum when a margin note narrows a column).
- [ ] Lines cut by a window's top edge are captioned as whole lines with their full text (2,438 of 143,941 rows):
      count a line whole only if its x-height band is inside.
- [ ] Caption grammar: "carries 1 lines", "carries 0 lines of cursive handwriting"; change it only with the next caption
      rebuild (the trained models and `diffu_moss.sample_caption` read the grammar as it is).
- [ ] Templates from scans (YOLO26): a `DetectLayoutStep` beside `LoadLayoutStep` for a page image, writing the same
      `Layout`; checked on GT pages; `ultralytics` is AGPL-3.0 (a public studio needs compliance).
- [ ] Templates outside the GT: DocLayout-YOLO's Mesh-candidate BestFit as a template generator (reimplemented from
      arXiv 2410.12628; its code is AGPL-3.0), and real GT regions pasted into BestFit layouts as a baseline.

## Quality control of drawn pages

- [ ] Does the TrOCR read-back reject correct lines? Measure the share of real held-out lines it tags unclear (CPU, ~10
      minutes); above 20 %, a line-verification judge (a VLM asked whether a line shows exactly its text) is worth
      building.
- [ ] Embeddings probed first (TIPSv2-L/SO400m, Nemotron-3.5-Embed-1B): does kNN find the right writer, does a linear
      probe tell real from drawn, as well as the writer-ID CNN? Each later detector adopted only if it beats a label-free
      kNN baseline.
- [ ] Training crops cut from the wrong image have their boxes on blank paper (fixed for Byggningskollegium's JPEG/TIFF
      pairs): check a whole set by reading its real crops back.

## Repo

- [ ] Publish our blocks to the Hub (`diffusers-cli custom_blocks`) if others should use them.
