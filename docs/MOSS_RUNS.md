# MOSS-Image runs: the experiment log

One entry per run: the question it answers, its setup, how large its test was and its result. The trainings ran on
Leonardo, the drawing and speed tests on the DGX Spark (their rows say so). Paths are relative to the project's `$WORK`
on Leonardo, or under `~/diffu_queue` on the Spark; each run folder also holds a `run.json` with its facts beside the
trainer's own records. The full entries (job numbers, chains, retries, every measurement) are in git history: `git
show e9879da:docs/MOSS_RUNS.md`. How to run: [MOSS_HPC.md](MOSS_HPC.md); the model and trainer: [MOSS.md](MOSS.md).

## What works and what does not (12 Dec 2026)

One table of what the tests below have shown, how large each test was, and how sure it is. "Gap": how much nearer a
drawn page's lines lie to the scribe it was told to follow than to the other scribe, by the writer identifier (real
pages: +0.174, 23 of 24 above zero). A row is **settled** when the direction is clear at its size, **weak** when the
test was too small or flawed to rest on.

| Control | Result | Test size | How sure |
|---|---|---|---|
| Template: layout, line boxes, text | Works | every drawing since 20 Nov | Settled |
| Paper sample: paper, tone, look | Works | crossed swaps of 7 Dec, 4 drawings a page | Settled |
| Whole sample steers the hand, whole pages | Partly, more with a stronger dial: by strokes unaided 10 of 24 lean to the other scribe (gap +0.017); sample's influence at 2, 12 of 24 (-0.030); **at 5, 18 of 24 (-0.073)**; at 8 no further (12 of 17 drawn, -0.059; the ink a little harsher); zoomed, the letter forms move towards the other hand, and a page at 5 is clean, without artefacts | 24 held-out pages, a different other scribe each (`pages_varied`, `pages_ref2`, `pages_ref5`, 12 Dec) | Settled: the dial helps on pages, still below windows |
| Why whole pages follow less: writing scale | Within windows size matters: the same 48 drawn at half size (`--shrink 0.5`, sample's influence 2) 30 of 48 lean to the other scribe (-0.040) against 44 of 48 (-0.165). On pages it does not close the gap: pages in bands at window scale with the influence at 5, 11 of 16 (-0.090), no better than the same pages whole at 5; and window-sized writing on whole pages did not help on 21 Nov (`bigpages_base`) | 48 windows (`windows_half`), 16 pages (`pieces_ref5`) | Settled: size is not why pages follow less |
| Why whole pages follow less: the layout | The page's own sample on the other scribe's layout: 34 of 48 stay nearer the sample's scribe, gap +0.081 against +0.245 on its own layout; the other sample on its own layout -0.256, 48 of 48 | 48 windows (`windows_layout`) | Settled: the layout carries part of the hand (its words' widths and spacing), the sample still leads |
| Why whole pages follow less: the training pairs | The model's set pairs each window with the other window of its page, each whole page with the nearest page of its volume (mostly the facing page). By the test judge's strokes, page cosine to its sample: median 0.983 (5th percentile 0.832) against two windows of one page 0.993 (0.974) and pages of other volumes 0.687 (0.509); 6.5 % of page pairs lie nearer other volumes than one page, the judge's own error rate on other volumes (6.5 %); a third are less alike than two windows of one page | 300 pairs of each kind from `page_pairs_full_2mp_near` (`hand_eval/pair_hands`, `~/diffu_queue/rlvr/pair_hands.py`) | Weak cause: few page pairs are two hands; pages are only somewhat looser pairs than windows |
| Whole sample steers the hand, windows | Follows: by strokes unaided 38 of 48 lean to the other scribe (-0.097); with the sample's influence at 2, **44 of 48** (-0.165); scale 5 no further (16 windows) | 48 windows, a different other scribe each (`windows_varied`, `windows_ref2all`), zoomed and looked at | Settled |
| A page drawn in bands at window scale | Not a fix: unaided +0.043, 6 of 8 (grey-line score); with the sample's influence at 2, 5 of 8 by strokes (-0.033) | 8 pages (`pieces_base`, `pieces_ref2`) | Weak (small) |
| A crop per region steers that region's hand (three trainings: crops, ink-only crops, crops named in the prompt) | Does not: -0.110, -0.124, -0.123; 6, 4, 4 of 24 above zero | 24 held-out pages each | Settled |
| Regions of one page in different hands | Does not: both arrangements come out as one page in its own hand | 2 of 18 pages looked at, not scored | Weak (small, unscored), agrees with the row above |
| RLVR, one gradient pass through a rank-16 adapter | Does not move the hand: -0.12 to -0.14 over 200 steps; nor on 6 fixed pages with the reward leading | 9-19 regions a group of steps, reward judge only | Settled for this cheap form only; says nothing of RL done as the papers do it |
| Training loss as a signal | Says nothing: 0.59 to 0.57 while the hand tests do not move | three runs of 1,500 steps | Settled |

**Not yet tried** (from the literature read on 12 Dec, DRaFT 2309.17400, Flow-GRPO 2505.05470, DiffBrush 2508.03256
and others): the sample's influence turned up at drawing time on whole pages (on windows scale 2 works, below; whole
pages queued 12 Dec); training with the sample left out part of the time, the sample from another page, the other cues
dropped often and the loss weighted to the ink; a winner-and-loser training on swapped samples; RL that scores the
finished page over thousands of steps. The papers' methods amplify what a model already does a little, so RL comes
after a training that makes the sample read.

**How others do it** (second reading, 12 Dec: DocDjinn 2602.21824, Eruku 2510.23240, DiffBrush 2508.03256, DreamO
2504.16915, LAMIC 2508.00477 read; FLUX.1 Kontext 2506.15742 and UNO 2504.02160 in part; the FLUX.2 and Qwen-Image-Edit
pipelines' code): no published system draws a whole handwritten page in one pass with a hand per region; the ones that
follow a hand work on words or lines 64 px high and compose pages in several passes. Multi-reference models give each
reference its own index (ours share one, told apart by offset) and a training signal that ties it to its region, and
build pairs in which the reference is the only source of the style (UNO: references cut from the target's own source
make the model ignore them). So the line to try: the page in one pass for layout and paper, then each region drawn
again at writing scale from its own sample.

**Scoring (12 Dec):** hand results are by strokes only (`~/diffu_queue/rlvr/score_strokes.py`: lines binarized, read by the test judge; each scribe's centre from its real window or page). The grey-line writer identifier reads paper with the hand and understates or overstates it.

**Rule for the tests from here:** 48 held-out items or more, a different other scribe for each, scored and looked at,
before a result is called settled.

## The model and data

- **Data**: the whole handwritten GT at 2 MP (`moss/page_pairs_full_2mp_near`): 143,375 training rows (whole pages and
  up to 2 windows a page), 11,919 held out by volume, each with the nearest page of its volume as its sample, sized at
  the target's writing scale (`legible`). Cached in the content mix with a look change for half the sample-form
  entries (`moss/cache_full_2mp`, rebuilt 11 Nov after the form fault, Notes).
- **The model's set** (`moss/cache_above_2mp`): all 27,350 sibling windows (the sample is the other window of the same
  page, so certainly the same scribe) beside as many whole pages drawn at random.
- **The model**: `moss/runs/full_above2mp`, a full fine-tune of the released Base at 2 MP with the sample's tokens above
  the page's (`--reference-place above`), 10,257 steps (three passes of 16 samples on 8 A100s, the last sixth wound
  down); every test draws with its **step 10,257 EMA** (published as `Gabriel/diffu-moss-above`).
- **Drawing**: guidance 2 rather than MOSS-Image's 3, guided over the first half of the steps on the Space (28 Euler
  steps, shift 5); the negative prompt (tags or empty) and the block-22 skip make no difference.
- **Students**: **i** (8 steps, regression plus distribution matching; the Space's fast mode since 23 Nov) and **j**
  (4 steps, matching alone; the cleanest, 218 of 219 lines, not in the Space yet). Every other student is superseded.

## The audit and the recipe (11-12 Nov 2026)

Why the hand did not follow on run B: [MOSS_AUDIT.md](MOSS_AUDIT.md).

| Run | Question | Setup and test | Result |
|---|---|---|---|
| **Size-grouped rounds** (`moss/runs/tune_2mp/run_sizeblock`) | A sharded round runs at the pace of its largest sample: does sorting samples by size inside blocks of 32 rounds help? | `--size-block 32`, 36 steps of the 2 MP probe on 8 A100s | 15.2 s a step against 19.1, 24.3 GB a GPU, the same loss (0.5997 against 0.6000, steps 7-30). On in every run since |
| **Sibling pilot** (`moss/runs/pilot_siblings/{over,above,above_base}`) | Does a sample certainly by the same scribe, and the sample's place, make the hand follow? | 8,576 sibling window pairs at 1 MP (`moss/cache_siblings_1mp`); three arms: B's step 7,000 with the sample over the page, B with it above, the released Base with it above; 8 swaps each by the writer identifier | Nearer the sample given in 6 of 8 (gap +0.036), 7 of 8 (+0.076) and **7 of 8 (+0.104)**; B before: 1 of 8 (-0.103). For Base-above another scribe's sample raises the error on the lines by 17.3 % at sigma 0.95 and 8.0 % at 0.85 (B: 0.43 % and 0.05 %). The recipe of the full run |

## The sample-above model (13-20 Nov 2026)

| Run | Question | Setup and test | Result |
|---|---|---|---|
| **The run** (`moss/runs/full_above2mp`) | The sibling pilot's best arm at full scale | From Base, `cache_above_2mp`, sample above, three passes of 16 a step (10,257 steps), the last sixth wound down, EMA 0.999, size blocks 32, 2 nodes; mostly a chain of 30-minute debug-QOS jobs (MOSS_HPC.md) | Done; ~17 s a step, 21-25 GB a GPU. Loss in 500-step means 0.620 (steps 1-500), 0.607 (to 2,000), 0.601-0.602 (3,000-5,000). **Six held-out pages drawn at steps 1,000-5,000** (`runs/check_steps`, same noise): at 1,000 the hand is the model's own whatever the sample; by 2,000 it takes the sample's pen, slant and ink; 3,000-5,000 barely differ. Layout, line breaks and paper follow at every step |
| **Scaling, resume and HSDP** (`moss/runs/scale`) | How many nodes for a large run, what a resume costs there | From Base on `cache_above_2mp`, the run's settings, ~15-20 min each | Seconds a step (median / mean), GB a GPU: 2 nodes at 16 a step 16.8 / 18.3, 25; 4 nodes at 16 9.7 / 13.1, 19; 8 nodes at 32 13.2 / 15.8, 17: per sample 1.14, 0.82, 0.50 s (1.4x and 2.3x of 2 nodes). HSDP (`--replicas 8`) 11.0 / 13.1 s, 32.7 GB, 0.41 s a sample (2.8x). A resume on 8 nodes ~10 min (each node reads the ~40 GB state) against ~3.5 on 2 |
| **Template test** (Spark, `~/diffu_queue/templates/set1/out_above10257`) | Does the model draw new layouts in a sample's look and hand? | 30 page jobs (18 templates, samples from unseen volumes), 2 MP, guidance 2 | 24 drawn (6 dense registers pass the text encoder's 4,096 tokens). Layout and text followed; paper and kind of scan from the sample; the hand moves toward the sample's pen weight but stays a tidy hand of the period |
| **Reference guidance** (Spark, `~/diffu_queue/refguide_1118`) | Does a third pass toward the sample make the hand follow? | The 12 swaps, reference scale 1, 2 and 3, same noise; 3 swaps looked at closely | By eye no change of letters or pen; paper and ink tint move slightly at 3. Judged by eye at page scale; the stroke-scored window test of 12 Dec ("Windows, the sample's influence turned up") finds the opposite at scale 2 |
| **Zoomed sample for whole pages** (`moss/runs/zoom_test`) | Does a whole page take the hand better from a window of the sample page at a window's letter size? | 8 held-out whole pages x 4 donor pages of other volumes, each donor whole and zoomed, same noise: 64 drawings, measured (stroke width, slant, ink) and read at full size | Mixed. The pen's weight follows the donor on every page (heavy donors 8-12 px strokes, light 4-7 px), and paper, scan and ink colour. Letter forms follow the donor on the 3 pages of 16th-century short-entry accounts and not on the 5 running-text pages. The zoom brought an upright book hand through on 4 of 8 pages against 1 of 8 whole, less legibly |

## Guidance (20 Nov 2026)

| Run | Question | Setup and test | Result |
|---|---|---|---|
| **Guidance against the sample pages** (`moss/runs/guidance_sweep`) | At which guidance is the ink the sample's? | 6 held-out pages, 50 steps at guidance 1.5-3.0, ink as CIE Lab of the strokes' cores, stroke width as the mean horizontal run; then the 12 swaps at 2.0 | Ink distance to the sample (Delta E) 11.0, 7.8, **5.2**, 3.2 at 3.0, 2.5, 2.0, 1.5; strokes x1.23, x1.18, x1.13, x1.06 of the sample's. The same words at 3.0, 2.0 and 1.5 (some capitals change at 1.5). Swaps at 2.0: nearer the donor's look than its own page's on 11 of 12 by paper, 10 by ink; read back, CER 0.034 against 0.030 at 3.0 (248 lines). Guidance 2 taken |
| **Projected guidance and a guidance interval** (Spark, `~/diffu_queue/space_perf/apg_out`) | Does adaptive projected guidance, or guidance over part of the steps, keep guidance 3's text without its dark ink? | The Space's path, 28 steps, 2 pages, seed 7 | Nothing beat plain guidance 2. APG alone changed nothing; with momentum it drew guidance 2's page. **Guidance 2 over the first half of the steps draws guidance 2's page** (ink L 35.3 and 29.4; 15/15 and 26/27 lines) in 26 % less time; over the first third the letter lost 4 of 15 lines. The Space guides the first half |

## Distillation (20-26 Nov 2026)

On-policy distillation of the step-10,257 EMA into an unguided LoRA student ([MOSS.md](MOSS.md), "Distillation").
Template tests use the Space's six template pages (106 lines) and four templates at three seeds (219 lines).

| Run | Question | Setup and test | Result |
|---|---|---|---|
| **Student a** (`moss/runs/distill_a`) | Does an 8-step unguided student keep the pages at about a twelfth of the DiT passes? | Rank 64, teacher 50 steps at guidance 3, learning rate 2e-5, stopped at step 116 (~49 s a step on 8 A100s); 6 held-out pages and 12 swaps | The method works: the teacher in 8 unguided steps is pale and garbled (ink darkness 0.43, strokes 3.7 px), the student matches the teacher's 50 guided steps (0.58 against 0.59, 5.2 against 5.3 px). It copies the teacher's dark ink (9.5 from the sample). Merged into bfloat16 it is weaker (0.52, 4.8 px): drawn unmerged |
| **Students d and e** (`moss/runs/distill_d`, `distill_e`) | Does a teacher at lower guidance give a student the sample's ink? | Rank 128, learning rate 1e-4, 400 steps of 16 on 4 nodes, teachers at guidance 2.0 (d) and 1.5 (e) | Each became its teacher by step 200: ink 5.4 and 3.3 from the sample (teachers 5.2 and 3.2); e reads back at CER 0.059 (its teacher 0.061, 124 lines). On the Space's templates the gain is small (ink distance 19.3 for a, 16.2 for d, 15.6 for e at step 100). Guidance on a student darkens its ink and sharpens its text at twice the passes (d, guidance 1, 1.5, 2: ink L 24.5, 17.0, 12.6; CER 0.105, 0.034, 0.017). e's live pages smeared and struck lines through (13/15, 15/18, 25/27, 12/13 lines): not good enough |
| **Student i** (`moss/runs/distill_i`) | Does a distribution-matching term (DMD) beside e's regression give clean pages? | e's recipe with `--matching 1.0 --fake-updates 5`, 400 steps, 117 s a step | Cleaner: 98 of 106 lines (e 94), no struck words at the tested seeds; 205 of 219 over seeds (struck or dashed lines on 4 of 12 pages). Follows the sample as little as e (the faint 1687 sample, ink L 48.7, drawn at 29.3). Level from step 200 (100, 99, 100, 98 lines at steps 100-400): longer is not the way. In the Space since 23 Nov |
| **A published 4-step LoRA on our DiT** (Spark, `akhaliq/MOSS-Image-SFT-4-steps` rev 2ded95c; `~/diffu_queue/space_perf/student_out/turbo_4`) | Does a LoRA distilled from MOSS-Image-SFT by matching alone transfer to our fine-tuned DiT? | Merged in float32, 4 and 8 steps, guidance 1 | It transfers: 103 of 106 lines at 4 steps, 215 of 219 over seeds, no struck line. Against it: flat clean paper, soft strokes, garbled small words, the seeds of a template nearly one page, ink too faint on the register (L 45-50 against the sample's 33.8) |
| **Student j** (`moss/runs/distill_j`) | Does that matching-only recipe, run against our teacher, give a clean 4-step student that keeps our paper, ink and variety? | From i at step 400, 4 steps, `--matching-whole --matching-pull velocity --matching-level-beta 2.5 --fake-updates 1 --fake-learning-rate 1e-5 --beta1 0`, learning rate 5e-6, teacher guidance 2, rank 128, 600 steps of 16 on 4 nodes, gradients through the last 2 of 4 steps (all 4 ran out of memory on 64 GB), ~50 s a step | **The cleanest of the three**: 218 of 219 lines over seeds (the 4-step LoRA 215, i 205), no line struck through; keeps our ink's strength; varies between seeds as i does. Six templates 15/15, 16/18, 26/27, 13/13, 15/15, 18/18. The faint 1687 sample still too dark (L 30 against 49), as every model |

## The demo Space's path (20-22 Nov 2026)

New pages laid out as boxes with invented text and a sample of another document, on the Spark unless said.

| Run | Question | Setup and test | Result |
|---|---|---|---|
| **New pages from boxes** (`~/diffu_queue/space_smoke/run1`-`run3`) | Does the model draw invented layouts from a sample without line boxes? | The Space's code, 4 templates, 4 public sample pages (1584-1595, 1687, 1701, 1765), student a and the model at 28 steps, seed 7 | **Text as given**: the letter 15/15 lines (CER 0.011 student, 0.018 guided), minutes 17/18, register 26/27, certificate 13/13. **Paper and kind of scan follow** (Delta E 2-3). **Ink does not** (the faint 1687 sample, L 49: student L 23, model L 17). **Hand does not**: the same letter from four samples in one hand. Lines flagged printed are written by hand |
| **The faint sample and the sample's size** (`~/diffu_queue/space_perf/extra_out`) | Is the too-dark ink the student's or the model's? | The model at 28 steps, guidance 1-3, on the letter from the 1687 sample; samples shrunk to the page's pitch against shown at their own size | The model's: L 20.9, 20.2, 16.8 at guidance 1.5, 2, 3 (sample 48.7); at guidance 1 no line readable. A sample shrunk to the page's pitch loses its ink (8e3d: L 13.3, 28.7 from the sample; at its own size 26.3, 12.4 from it). The Space now shows large writing at its own size (`filling_zoom`) |
| **Settings that do not fix the ink** (`neg_out`, `palette_out`) | Do the block-22 skip, the tag negative prompt, or the sample's colours as a `palette` in the prompt change the ink? | 4 pages, seed 7, each setting on and off | No: the same page (ink L within 0.5 on three pages for the skip and prompt; the faint 1687 sample moves 21.4-26.8, still far too dark; the palette changes L by under 1.5). Defaults kept |
| **The model in few steps** (`few_out`) | Does the model itself write the page in few guided steps? | 10, 14 and 18 steps, guidance 2 over the first half, 2 pages | 10 steps: 13/15 and 26/27 lines, ink 6.5 and 5.4 from the sample, 95 and 88 s (28 steps: 15/15, 26/27, 250 and 217 s). Not added to the Space |
| **Caption dropout to the empty prompt** (Leonardo, `moss/runs/dropout_long`) | Does training with 10 % of prompts replaced by the empty prompt change guidance, ink or hand? | From step 10,257 EMA, 2,000 steps of 16, control and dropout arms; 3 held-out pages at 50 steps, guidance 2, then 4 Space templates | Mixed. Held-out pages: dropout ink 2.3, 2.5, 6.8 from the sample against the control's 9.4, 3.8, 9.5 and the model before 6.0, 3.8, 7.8. **Templates: the dropout arm follows the ink least** (L 18.6, 18.1, 23.8, 17.4 against the model before 35.3, 26.3, 29.4, 21.4 and samples 38.3, 37.9, 33.8, 48.7), cleaner lines. Not adopted; why the two tests differ is not found. One seed |

## Drawing and training speed (20-21 Nov 2026)

On the Spark unless said; a 2 MP page with a sample, seed 7.

| Run | Question | Setup and test | Result |
|---|---|---|---|
| **Where a fast page's time goes; the LoRA in bfloat16** (`space_perf/perf_out`, `lora_out`) | Where does the time of a student's page go? | Every stage timed, one page under `torch.profiler`, then the LoRA cast to bfloat16 (`cast_lora`), 3 pages | The DiT's passes are 94 % (72.3 of 77.5 s); a pass costs 0.59-0.66 s per thousand tokens (4.4 s at 7,500, 9.0 s at 13,900). The float32 LoRA added 73 % to a pass; **cast to bfloat16 the same page 18-27 % faster a pass** (same lines and strokes, PSNR 31-33 dB) |
| **Compiled blocks and MXFP8** (`space_perf/bench.jsonl`) | What do `torch.compile` of the joint blocks and MXFP8 give? | `bench_inference`, 1184 x 1680 without a sample, 8 guided steps | **Compiled 1.74x a step** (6.75 -> 3.88 s), the same memory and page (latent cosine 0.984). MXFP8 compiled 2.41x (28 GB), lighter ink and some letters changed (cosine 0.934); with the text encoder too 2.34x, 22 GB (0.864). Not measured with a sample |
| **UniPC and the step cache** (`space_perf/guided_out`) | Does a guided page draw sooner in fewer passes? | Euler 28, UniPC 16, Euler 28 with a first-block cache (threshold 0.05); 2 pages, guidance 2 | Both 44-47 % less time, read back the same (14/15, 17/18 lines), ink and strokes within the pages' spread; UniPC garbled one word. Too few pages to change a default |
| **A smaller sample** (`space_perf/crop_out`) | Does a smaller sample draw sooner? | Whole sample window, half and a quarter of it, 3 pages | 15-32 % faster a pass but less of the sample's ink and pen, most from a faint sample (1687: L 25.3, 9.2, 8.4). The Space keeps the whole window |
| **The leaner RMSNorm** (`space_perf/norm_page_out`) | What does the norm without its float32 round trip save? | One norm on 15,000 x 3,072 tokens; then the Space's pages | 7.81 -> 3.88 ms a call, the same numbers to a rounding step; 7-8 % of a pass, the same pages. Now `RMSNorm.forward` |
| **One compiled package for both modes** (`space_perf/aoti_fused_out`; live ZeroGPU) | Can fast and guided modes run every block from one AOTInductor package? | Register template, fast 8 steps and guided 28, eager against packaged | 1.5x a pass (fast 5.68 -> 3.78 s, guided 5.43 -> 3.73), PSNR 35-36 dB to eager, same lines. Live on ZeroGPU a fast page in 14-15 s (23 s eager). Merging a student into the weights draws the same page about a tenth sooner |
| **Compiled blocks in training** (Leonardo, `moss/runs/tune_2mp/norm-*`) | What do compiled joint blocks and the leaner norm give a 2 MP training step under FSDP2? | The 30-step probe (B's step 7,000, 16 a step, 2 nodes), eager and compiled | Eager 17.41 s a step (18.36 on 9 Nov), compiled **14.4 s (17 % less)**, 22.0 against 24.1 GB, losses equal to the third or fourth place. Compiling needs `module load gcc/12.2.0` (the nodes' g++ 8.5 fails) |

## Following the hand: crops per region, whole pages and windows (22 Nov - 12 Dec 2026)

Unless said: from step 10,257 EMA, 2 nodes, the last 300 steps wound down to 0, EMA 0.99; the swap test draws each
held-out item from the same noise with its own scribe's sample and with another's (50 Euler steps, guidance 3) and
scores the writer identifier's gap. Before 8 Dec the "other" samples came from a picker that gave most items one and
the same other scribe (found in "A whole page drawn in pieces"); the rows of 8-12 Dec use a different other scribe for
each item.

| Run | Question | Setup and test | Result |
|---|---|---|---|
| **Region pilot** (`moss/runs/region_pilot/{over,beside}`) | Does a crop of another region of the same page, over each region's box or beside the page, follow the hand better than one whole sample? | Crops of whole regions from the sibling window (`moss/crops_over`: 9,472 windows, 12,011 crops, ~6,000 tokens a window at the median), all at reference index 1, 480 steps; 4 held-out single-region windows, then the Space's templates (Spark) | On the windows both write as the whole-sample model (over the box the cleaner). On the templates no gain: the register's names garbled (24/27 lines), a dark ground, book edge and thumb drawn round the page |
| **Region crops, 2,000 steps** (`moss/runs/region_long/over`) | Is the pilot too short? | The over arm, 2,000 steps; the templates, then the swap test on 8 held-out windows with a crop per region (`hand_eval/region_swap`) | Templates: paper and ink follow (ink distance 2.5-9 against the pilot's 26-31; the 1687 sample L 16 against 49), the dark ground gone; the hand stays the template's neat hand. Swap: own crops 6 of 8 (+0.216; whole sample +0.209), other's 8 of 8 (+0.185; +0.198): **as well as one whole sample, no better** |
| **Hand-following run** (`moss/runs/hand_run/{sib,sib_low}`) | Does training on the sibling windows alone, or weighted to the clean end of the noise, make the hand follow? | 2,000 steps on `cache_sib_2mp_full`, MOSS's noise levels and `--sigma-shift 1/3`; swap test on 8 of 48 held-out windows (`moss/hand_eval`) | No gain: own sample 6 of 8 (+0.209 before, +0.207 `sib_low`, +0.206 `sib` at 1,000), other 8 of 8 (+0.19-0.21); real windows +0.231. The three models' drawings are near copies |
| **Paper sample + a crop per box** (`moss/runs/paper_crops/over`) | Does the DiT take the paper from a whole sample and the hand from a crop over each box, each swappable? | 2,000 steps on `cache_crops_kept` (crops plus the kept whole sample); crossed swap on 8 windows (table below) | The DiT takes paper and hand both from the whole sample and does not read the crops' hand; the paper nearer the whole sample in 22 of 32. In training both show one scribe |
| **Paper-only sample + a crop per box** (`moss/runs/paper_only/over`) | With the whole sample's writing taken out (`--paper-sample`), is the hand taken from the crops? | From `region_long` step 2,000, 2,000 steps on `cache_crops_paper`; crossed swap on 8 windows | On windows the hand follows the crops in three of four crossings (own paper with other crops: -0.013, 5 of 8, was -0.211, 2 of 8). The paper is a blend leaning to the crops (nearer the paper sample in 8 of 16): the crops carry their own paper |
| **Where the Space's path loses the hand** (`moss/hand_eval/space_real`) | Which input of the Space's path loses the hand that windows keep? | 8 held-out windows, one input changed at a time: the Space's prompt, its sample cut, both, the Letter template; round 2 the Letter's words in a real window, the template with the sample at the page's pitch, slots as tall as the sample's lines | Own / other sample: direct 6 of 8 +0.209 / 8 of 8 +0.198; Space prompt +0.205 / +0.209; sample cut +0.216 / +0.194; both +0.214 / +0.200; **Letter template 5 of 8 +0.068 / 6 of 8 +0.035**. Letter words in a real window +0.203 / +0.162; template at page pitch +0.047 / +0.004; tall slots +0.060 / +0.036. **The template's layout loses it: a whole page**, not its words or writing size |
| **Swap test on whole pages** (`moss/hand_eval/pages_base`, `pages_sib_2000`) | Do real held-out whole pages keep the hand? | 24 of 48 held-out whole pages (`val_pages.jsonl`), step 10,257 and the `sib` arm | No: own sample 21 of 24 (+0.163), other 11 of 24 (-0.003); `sib` +0.171 and +0.033; real pages +0.217. The page takes the other sample's paper and keeps its own hand. No trend with line height over 39-69 px (correlation 0.08). 17 of 24 had one other scribe: see `pages_varied` |
| **Whole pages with window-sized writing** (`moss/hand_eval/bigpages_base`) | Is it the writing's size? | 8 held-out whole pages with line boxes of 80-118 px | Not the size: own +0.177 (8 of 8), other +0.050 (4 of 8); `sib` +0.174 and +0.011. 6 of the 8 shared one other sample |
| **Whole pages, crops from the sample page** (`moss/runs/pages_sample/over`, `pages_ink/over`, `pages_bind/over`) | Do whole pages take the hand from a crop over each region, with the paper from a paper-only sample? | From `paper_only` step 2,000, 1,500 steps of 16 on 10,000 whole pages (`cache_pages_10k`; crops cut from the sample page, `--pages-from-sample`: 16,664 crops, 8,195 pages with a block of writing). Arms: crops with their paper; ink-only crops (`--ink-crops`); the prompt naming the crops (`--bind-prompt`). Crossed swap on 24 held-out whole pages | **The crops' hand is not taken** in any arm (table below): own paper with another scribe's crops -0.110, -0.124, -0.123 (6, 4, 4 of 24), no better than the windows-only weights before (-0.083). Looked at: the page keeps its own hand line for line. Two-hands pages (bind arm, 2 of 18 looked at): every region in the page's own hand |
| **A whole page drawn in pieces** (`moss/hand_eval/pieces_base`) | Does a page drawn as windows (bands at window scale, denoised together) follow the hand? | 8 whole pages at line boxes of 90 px as 3-5 bands of ~2 MP, overlaps blended, a window of the sample page as the sample; no training | A little better, not a fix: own +0.178 (7 of 8), other +0.043 (6 of 8); the same pages whole +0.135 and +0.014. Bands join without a seam; paper and ink weight follow, letterforms stay the page's |
| **Whole pages, a different other scribe each** (`moss/hand_eval/pages_varied`) | Is "whole pages miss the hand" made by the one other scribe? | The 24 pages, each with another volume's page of the same colour kind, each used once | Whole pages miss the hand on a fair list too: own +0.144 (19 of 24), other **+0.070 (15 of 24)**; real pages +0.174 (23 of 24). By eye the gain is paper and ink weight, not letterforms |
| **Windows, a different other scribe each** (`moss/hand_eval/windows_varied`) | Does the hand follow on windows at all? | 48 held-out windows, each with a different other scribe (47 samples); scored by strokes only (lines binarized, the test judge: `rlvr/score_strokes.py`) | **The hand follows on windows**: own sample +0.245 (47 of 48 nearer own); other scribe's sample **-0.097, 38 of 48 nearer the other**. Looked at zoomed: the letter forms change. The grey-line identifier (+0.099, 33 of 48) reads paper with the hand and understates it |
| **Windows, the sample's influence turned up** (`moss/hand_eval/windows_ref2`, `windows_ref5`) | Does pushing what the sample alone changes help? | The first 16 windows, one more pass a step: guided velocity plus `--ref-scale` x (with the sample - without it, same prompt), scales 2 and 5 | **Scale 2: 16 of 16 to the other scribe by strokes (-0.210)**; scale 5 no further (-0.219); the same 16 unaided -0.06 to -0.10. Zoomed: the other scribe's letter forms, heavy strokes and minims. Whole pages at scale 2 queued 12 Dec |
| **RLVR pilots** (Spark, `rlvr/pilot1`, `rlvr/pilot2b`) | Does a reward for each region written in its crop's hand teach it? | From `pages_ink` step 1,500 EMA, a rank-16 LoRA on the attention projections; a page drawn to a middle noise level, one guided pass with gradients, 5 lines a region scored by a stroke-only writer judge (a second judge on other volumes kept for testing); the diffusion loss every other step. Pilot 1: 200 steps on 493 pages, rate 1e-4; pilot 2: 6 fixed pages, 120 steps, rate 3e-4, the reward up to 30x the diffusion loss's gradient | Nothing learnt. Regions given the donor's crop stay nearer their own scribe: pilot 1 -0.112 to -0.233 over 25-step groups (-0.142 at the end), own-crop regions +0.17 to +0.34; pilot 2 -0.030 to -0.181. One gradient pass through a small adapter does not move the hand. 57 s a step, 69 GB |

The crossed swap: gap to the crops' scribe (items nearer it), paper sample x crops, own or the other scribe's.

| Run (test items) | Own paper, own crops | Own paper, other crops | Other paper, own crops | Other paper, other crops |
|---|---|---|---|---|
| `paper_crops` (8 windows; a whole sample for paper) | +0.212 (6) | -0.211 (2) | -0.171 (1) | +0.184 (7) |
| `paper_only` (8 windows) | +0.220 (6) | -0.013 (5) | +0.187 (6) | +0.176 (7) |
| `paper_only` weights (24 whole pages) | +0.169 (22) | -0.083 (6) | +0.106 (18) | +0.057 (19) |
| `pages_sample` (24 whole pages) | +0.151 (22) | -0.110 (6) | +0.046 (16) | +0.012 (14) |
| `pages_ink` (24 whole pages) | +0.154 (21) | -0.124 (4) | +0.012 (12) | +0.031 (17) |
| `pages_bind` (24 whole pages) | +0.155 (20) | -0.123 (4) | +0.074 (16) | +0.007 (11) |

## An Old Swedish LoRA (25-27 Nov 2026)

| Run | Question | Setup and test | Result |
|---|---|---|---|
| **On the Spark** (`/mnt/scratch/fornsvensk_moss/lora_above`) | Can a LoRA kept apart from the above DiT draw medieval Old Swedish pages, as a Space option? | The owner's Old Swedish HTR set (390 charters and 38 openings of five books, all used) at 2 MP, 2,355 cache entries; rank 32 on step 10,257 EMA, 750 steps (62 s a step) | It learns the medieval hand (Gothic letter shapes, abbreviation marks) with text and layout right; not the parchment (paper stays light, ink too dark) except in the sample-look form. Read back by an Old Swedish HTR model (information only): real windows 7.3 % CER, the above model 16.6 %, step 750 15.8 %. Step 750 is the Space's option |
| **Longer, on Leonardo** (`moss/fornsvensk/runs/lr1e4`, `lr2e4`) | Do 3,000 steps learn each sample's hand, ink and parchment? | 24 charters held out, 743 rows; rank 32, 2 a step, 3,000 steps at learning rates 1e-4 and 2e-4; 6 held-out entries at steps 1,000-3,000 | A believable 15th-century charter hand from step 1,000; steps and rates look alike. Still not followed: the parchment's stains and wear, and the hand's irregularity |

## Notes

- **The form fault** (found 11 Nov, fixed in `c824264`): a cache built without `--limit` tied each pair's prompt form to
  its place in the manifest, so B's cache (`cache_full_b`) and the first 2 MP cache gave whole pages no sample-alone
  form and windows always a sample; `moss/check_mix.py` fails a tied cache. The 2 MP cache was rebuilt (each form about
  a third whole pages); the first build is kept as `cache_full_2mp_unmixed`.
- **A 2 MP training step on 8 A100s** (9-11 Nov, the 96-entry probe): 18.4 s a step, 25.0 GB a GPU at most (1 MP:
  10.1 s, 20.1 GB); one pass of the 2 MP set (8,961 steps) ~45.7 h. The GPUs are busy 94-96 %; a sharded round runs
  at the pace of its largest sample (fixed by size blocks); communication alone ~2.3 s a step. Memory: 21.5 GiB of
  tensors at the peak; a block left uncheckpointed costs ~5 GiB for 1/42 of the recompute, about 3 % a step at most.
- **Gaps in the record**: Leonardo's Booster nodes were reserved for maintenance 23-25 Nov; Leonardo's login nodes
  refused the office 10-11 Dec after a watcher retried ssh with an expired certificate (pilots ran on the Spark).

## Superseded runs

Runs whose recipe was replaced, that lost to another arm or were cancelled: one line each. Their full entries are in
git history (`git show f3322be:docs/MOSS_RUNS.md` for the 1 MP runs, `git show e9879da:docs/MOSS_RUNS.md` for the rest).

The 1 MP recipes, the sample laid over the page (1 MP set `moss/page_pairs_full_1mp`: 143,379 training rows, 54
collections, from Base at learning rate 5e-5, 16 a step, EMA 0.999):

- **Content pilot** (`full_c1`, before 7 Nov, the Spark): 2,500 steps of one sample from 55 collections: the look
  follows the sample, the hand does not.
- **B** (7-8 Nov; `moss/runs/full_b`): to step 7,000, validation flat from 6,000 (sample form 0.658); the look follows
  the sample, the hand does not (swap H1 1 of 18); its cache had the form fault; published as `Gabriel/diffu-moss-r6b`.
- **A, A′, A′ from B, N, B 2 MP** (7-13 Nov): cancelled before training; every training from 9 Nov is at 2 MP and the
  sibling pilot's `above` became the recipe.

The hand on B and before it (8-10 Nov):

- **One scribe's hand by an adapter on Base**: works (the 1715 letter book, Påhlman, landskapshandlingar);
  `Gabriel/diffu-moss-hand-*`.
- **Eight hands chosen by naming the collection** (full_r3): half works (writer ID Påhlman 88 %, Överståthållarämbetet
  69 %, Kopparberg 2 %, Göteborg 0 %); the sample page ignored.
- **Does the VAE lose the hand?** No: writer ID 0.59 on real lines, 0.57 encoded and decoded (47 pages).
- **Reference guidance 2 and 3 on B**: the look follows better (6 of 6 against 5 of 6), the hand not (H1 1 and 3 of 18).
- **The 1715 adapter on B** (Base's, or trained on B): the hand comes (80 and 74 of 124 lines; at B's step 7,000 28 of
  124); for three more scribes on B at step 7,000 none (0-1 of 124): the 250-step adapter recipe carries one scribe of
  four.
- **Per-scribe named adapters on B and Base** (11-12 Nov): the identifier names 81-95 % of lines, but by eye the letters
  are B's own.

From the audit and the sample-above run (11-17 Nov):

- **2 MP cache, first build**: had the form fault; kept as `cache_full_2mp_unmixed`.
- **`cache_above_2mp_few`**: the first sample-above set held only 9,472 sibling windows (16 % of steps); rebuilt with all
  27,350.
- **Smoke test, sample above** (`moss/runs/smoke_above`): 3 steps, `reference_place: above` saved in both configs.
- **The form probe on B** and **the template test on B**: B does not fall behind in the sample-alone form on whole
  pages; templates drawn in B's own hand. Repeated with the sample-above model.
- **Caption dropout pilot** (`moss/runs/pilot_dropout`, 480 steps, to the tag negative prompt): no difference; replaced
  by the 2,000-step run to the empty prompt.

Distillation:

- **Students b and c** (`distill_b`, `distill_c`): cancelled for d and e (b at step 20); repulsion acts as more guidance.
- **Student f** (teacher at guidance 1.25): never ran; d, e and i made it moot.
- **Students g and h** (`distill_g`, `distill_h`, `--swap 0.5`, teachers at 2.0 and 1.5): on the Space's templates they
  write cleaner and darker than e and follow the sample no better.

Crops and hands:

- **512 px crops** (`crops_*_512`): corners of their regions, half-lines cut mid-word; rebuilt as whole regions.
- **`pages_paper`** (stopped at step 40): a whole page's crops from its own other regions were mostly page numbers or
  headings (678 of 3,862 pages held a block of writing); replaced by crops from the sample page.
- **Regions of different hands on windows** (`hand_eval/mixed_hands`): no held-out window had two large regions; no
  answer.
