# MOSS-Image: our implementation and its training

In plain words: MOSS-Image is a scribe who writes a page from a plan that says, line by line, which words go in which
box. Our fine-tune also lays a sample page on the desk, above the sheet, and the scribe takes its paper, its kind of
scan and its pen's weight from it. A distilled student is the same scribe working from eight strokes of practice
instead of fifty: faster, a little less exact.

MOSS-Image (OpenMOSS; code and weights Apache-2.0) is the model: a 5B single-stream DiT with a frozen Qwen3.5-9B text
encoder and a VAE of 128 latent channels (diffusers' `AutoencoderKLFlux2`), whose Layout prompt writes every line's
exact text in its box. The package `packages/moss` (diffu-moss) is our own implementation, written from the published
design, around the released weights; nothing of the official pipeline is copied or run. This page is how it draws, the
model we draw with, what it is trained on and how it is trained and distilled. How a page becomes the crops it draws:
[PIPELINE.md](PIPELINE.md); every run and measurement: [MOSS_RUNS.md](MOSS_RUNS.md).

## The model

- **The DiT** (`transformer.py`): `MossTransformer`, 42 single-stream blocks over the image's and the prompt's tokens;
  the released Base transformer (or a merged LoRA or a full fine-tune, exported in diffusers format) loads into it by
  name, nothing missing or unexpected, and a hand LoRA loads onto it at draw time as a PEFT adapter ("Hand LoRAs",
  below).
- **The blocks** (`modular_pipelines/moss/`): `MossAutoBlocks` and `MossModularPipeline`. `MossLayoutPromptStep`
  compiles a crop plan's caption and lines into MOSS's Layout prompt (`layout_prompt.py`, as the MOSS prompt-enhancer
  skill compiles a draft): the caption's prose as the summary, a text item per line with its exact text and its box in
  pixels from the canvas centre (`yxyx`), the paper, fragments and ruled lines as objects. The prompt is encoded by the
  frozen text encoder (its last hidden states over the chat template, thinking enabled) and refused past 4,096 tokens,
  never cut (a 44-47-line page takes 1,500-2,500). The denoise step is `prepare_latents`, `set_timesteps` and a loop of
  `denoiser` and `after_denoiser` over the latents as tokens, and the page pipeline's line repair sits in that loop; the
  noise is drawn in fp32, the sampling grid is the shifted steps moved to the nearest level of the 1,000-step training
  grid (shift 5, MOSS's demo's), and guidance (MOSS's demo's scale is 3; "Guidance" below) combines in fp32 with the
  unconditional pass skipping block 22 (`uncond_skip_layers` in the model index). The VAE decodes (`latents.py`, which
  also encodes a drawn crop for a repair). On a tiny random model the blocks draw bit for bit what the verified
  scratchpad code drew, and that code redrew the official demo's published images at 20.9 and 26.2 dB.
- **A model directory** (`diffu-moss-init`): a `modular_model_index.json` naming `MossAutoBlocks`, the text encoder,
  tokenizer and VAE loading from the Base snapshot's folders, the DiT from the snapshot or a trained export. Nothing is
  copied. `takes_reference` is set only for a DiT of our reference training (read from its `export.json`).

      BASE=~/.cache/huggingface/hub/models--OpenMOSS-Team--MOSS-Image-Base/snapshots/85975793d8b3d432f1b6e27f352abaa4c2a4c0d3
      diffu-moss-init --base $BASE --out runs/moss/base
      diffu-moss-init --base $BASE --transformer models/dit/diffu-moss-above --out models/moss-above

- **Reference images** (sample pages): the DiT reads a reference's clean latents as tokens after the prompt's, on the
  reference axis (reference `k` at `k + 1`), modulated as at timestep 0, in every guidance pass; without one it is the
  released model bit for bit. Where its rows and columns lie against the page's is the DiT's `reference_place`
  (`transformer.py`: `token_positions`), read from its `config.json`: `over`, MOSS-Image's own, centre on centre, each
  sample token at the place of the page token under it, as suits an image to edit; or `above`, the sample's rows moved
  up so that its last row lies one above the page's first, its columns centred, nothing over the page. A sample page
  holds other lines at the page's places, so `above` is what the current model trained with (the sibling pilot:
  MOSS_RUNS.md). The released models were not trained with references, so a model directory takes one only when its
  DiT was. `MossReferenceEncodeStep`
  encodes a reference on its own grid after the page pipeline's `ReferenceGridStep` has sized it by the rule the DiT was
  trained on, which the model index names (`sample_size`, below; 0.5 MP when it names none), and the Layout prompt names
  "the sample image" where the caption cites `<ref_image_0>` (without a reference the citation is dropped). Reference
  guidance (`--reference-guidance`) adds a pass without it.
- **The sample's size** (`sample_size`, `diffu_page/draw/sample.py`): `half`, the first rule, shrinks a sample under
  0.5 MP whatever its target (too small to show a window's hand). `legible`, the current models' rule, sizes it at the target's writing scale: a whole page's sample at the target's pixel count, a window's a
  window of the sample page at the target's line pitch and size, cut around the middle of its lines (a line's box is
  its slot of one pitch, so a pitch is the boxes' median height). A training records its cache's rule beside each
  checkpoint (`export.json`, `adapter.json`), `diffu-moss-init` writes it into the model index when it is not `half`,
  and `ReferenceGridStep` sizes a sample by it: a whole page (`--whole-page`, a runner page) needs the sample image
  alone; a window needs the sample page's line boxes (a page job's `reference.lines`, `diffu-evaluate`'s
  `reference_lines`) and is refused without them, as is a rule it does not know, rather than drawn from a sample sized
  otherwise than in training. The SGLang plugin takes its reference sized already: size it so before.
- **Drawing**: `diffu-generate --model <MOSS dir>` (and `diffu-evaluate`, `diffu-studio`) draws through the page
  pipeline, at MOSS's own guidance (3) and shift (5) unless `--guidance` or `--sampling-shift` name others. `--lora
  hand=<adapter folder>` loads a hand LoRA onto the DiT ("Hand LoRAs", below); a LoRA of our reference training is
  merged into the DiT folder instead (`diffu-moss-export-ref`). `--reference` (a sample page) only for a DiT trained
  with references, its caption in the form it trained on (`--reference-caption`, below).

      jobs/spark_guard.sh --need-gb 50 --name pages -- uv run diffu-generate --model models/moss-above \
          --templates page_a.xml --text-from text.txt --title "the records of Överståthållarämbetet" \
          --paper yellowed --ink brown --reference sample_page.jpg --reference-caption sample \
          --whole-page --page-megapixels 2 --steps 28 --guidance 2 --out runs/pages_moss

## The sample-above model

[Gabriel/diffu-moss-above](https://huggingface.co/Gabriel/diffu-moss-above) is the model every page is drawn with: a
full fine-tune of the released Base at 2 MP with `--reference-place above`, 10,257 steps (three passes of 16 samples a
step on 8 A100s, the last sixth wound down, EMA 0.999; every test draws with the EMA). Its set is every sibling
pair of windows of the 2 MP page pairs (27,350: a window with the other window of its own page as its sample, so the
sample is the same scribe's for certain) and as many whole pages, in the content mix with look changes ("Training
data"). The [README](../README.md) has the commands that fetch it and write its model directory.

- **What it draws**: the layout and the text as given; the paper, the kind of scan (colour or greyscale) and the pen's
  weight from the sample. The letter forms follow the sample on windows (38 of 48 held-out windows lean to another
  scribe's sample by strokes; 16 of 16 with the sample's influence turned up to 2) and not on whole pages (+0.070 against
  a real page's +0.174), nor on the demo Space's templates; a faint sample's ink comes out too dark. The table "What
  works and what does not" in MOSS_RUNS.md is the current state.
- **How it is asked**: a whole page at 2 MP (`--whole-page --page-megapixels 2`, a job's `page_pixels`), the sample
  page in the `sample` form (nothing named in the prompt: the look comes from the sample alone).
- **Earlier models**: run B (`Gabriel/diffu-moss-r6b`, 1 MP, the sample laid over the page) and the hand adapters
  ("Hand LoRAs"); what each showed is one line under "Superseded runs" in MOSS_RUNS.md.

## Guidance

The code's default is MOSS-Image's own scale, 3 (`GUIDANCE_SCALE`); the measurements of 20 Nov support **2**, so pass
`--guidance 2` (`guidance_scale` in the draw settings). Measured on six held-out pages against the sample page each
was drawn with, at 50 steps:

| Guidance | Ink colour distance to the sample (Delta E) | Stroke width, of the sample's |
|---|---|---|
| 3.0 | 11.0 | x1.23 |
| 2.5 | 7.8 | x1.18 |
| 2.0 | 5.2 | x1.13 |
| 1.5 | 3.2 | x1.06 |

At 3 the ink is too dark and the strokes too thick. The words are the same at 3.0, 2.0 and 1.5 by reading; at 1.5 a
few capitals and one number change form, so 2 was taken over 1.5. Another page's sample is
followed at 2.0 as at 3.0 and its ink more closely (the twelve swaps; read back, mean CER 0.034 against 0.030).
Nothing tried beat plain guidance 2 for the ink: adaptive projected guidance changed nothing or drew guidance 2's
page, and neither the negative prompt (tags or empty), the block-22 skip nor a colour palette in the prompt moved it.
Reference guidance (`--reference-guidance`, a third pass a step) looked like no change of hand on 12 swaps judged by
eye (18 Nov); on windows scored by strokes, the sample's influence at 2 made 16 of 16 take the other scribe's hand
(12 Dec). Whole pages at scale 2 are the open test.

Guiding only the first half of the steps (`--guidance-stop 0.5`; the Space's `GUIDED_SHARE`) drew the same page in about
a quarter less time (the ink and the words are settled in the first half); over the first third a letter lost four of
its fifteen lines. The demo Space draws its guided pages so, 28 steps at guidance 2.

## Training data

Built on CPU by diffu-page's builders, cached once on the GPU by `diffu-moss-cache-pairs`.

- **Page pairs** (`python -m diffu_page.data.page_pairs`, the full fine-tune's data): every single page of the
  handwritten GT (an opening split into its two; a scan wider than tall that its lines cannot split skipped and counted),
  cut at `--megapixels` (2 MP for every training since 9 Nov) exactly as `diffu-generate --whole-page` plans it and
  prompted as drawing prompts it, with a sample page of its own volume sharing none of its lines (`--sample-pick
  nearest`: the other page of its opening, else the closest scan). Whole volumes are held out (`val.jsonl`); prompts
  past 4,096 tokens are skipped and counted; a stopped build resumes from the scans it recorded (`scanned/`);
  `build.json` records the settings and what became of every scan, page and window. `--windows-per-page N` adds up to N
  windows of each page (whole lines of one column, cut at the pages' pixels: larger letters), each a row with its
  page's sample. `python -m diffu_page.data.page_pair_forms` gives an older set's rows every prompt form, and `python -m
  diffu_page.data.page_pair_samples` gives a manifest's rows legible samples (each row's sample page cut at its
  target's writing scale, `samples/<row id>.jpg`).

      python -m diffu_page.data.page_pairs --gt-root <GT folder> --model runs/moss/base \
          --out data_pages/page_pairs_2mp --megapixels 2.0 --sample-pick nearest --workers 8 --windows-per-page 2
      python -m diffu_page.data.page_pair_samples --pairs data_pages/page_pairs_2mp/train.jsonl \
          --out data_pages/page_pairs_2mp/train_legible.jsonl --workers 4

- **Prompt forms** (`train/pairs.py`: `Variant`, `MIXES`): each pair is cached in one form, fixed per pair by a seed.
  The current models use the content mix (`--mix content`), which names no archive, years or hand: three fifths
  `sample` (the sample alone; the paper "the paper of the sample image": `--reference-caption sample`), a fifth
  `sample_look` (the sample and the look in words: `--reference-caption sample_look`) and a fifth `generic`, without
  the sample and naming nothing ("Flat, evenly lit archival scan of a handwritten page. The paper carries 40 lines of
  cursive handwriting."). The older named mix (the default) names a page's archive and years, and with them its hand:
  models trained on it drew the hand from the name and left their samples unread. Style pairs
  (`diffu_page.data.style_pairs`), the first reference pilots' data, have no content forms.
- **The cache** (`diffu-moss-cache-pairs`): each entry encoded exactly as drawing encodes it, by the model directory's
  own components; one safetensors file per entry, written whole, so a stopped run resumes; `entries.jsonl` and
  `cache.json` last. `--limit`, `--mix`, `--every-form` (a validation set: every form of the mix), `--latents-only`
  (for `--encode-text`), `--shard i --shards N` ([MOSS_HPC.md](MOSS_HPC.md)). `--restyle-share s` gives that share of
  the sample-form entries a look change for the page and its sample alike (`train/restyle.py`: microfilm, colourised or
  tinted, no pixel moved), so a page's look cannot come from its hand; `--hand-restyle-share s` a hand change for both
  alike (`HandRestyle`: strokes half a pixel thinner to a pixel thicker, a shear within the room the lines leave,
  `slant_bound`, up to 10 degrees, and a scale across of 0.85-1.15, the Layout boxes moved with it; a change that would
  move a box off its page or onto another's is refused and recorded). Each entry records its changes, the cache's
  record the mix and the sample-size rule. `diffu-draw-pairs` draws an entry back from its sample.

      diffu-moss-cache-pairs --model runs/moss/base --pairs data_pages/page_pairs_2mp/train_legible.jsonl \
          --out data_pages/cache_2mp --mix content --restyle-share 0.5

- **Sibling pairs** (the sample-above model's set): each window with the other window of its own page as its sample,
  cached beside as many whole pages. Their builders (`sibling_pairs.py`, `sibling_cache.py`) are kept with the runs on
  the cluster, not in this repo yet.
- **A sample per text region** (experiments; on whole pages the crops' hand is not read: MOSS_RUNS.md): each
  handwritten text region of a target (the lines of one PAGE `TextRegion`; its box the bounding box of its lines' slots)
  gets a crop of another region, scaled so its line pitch is the target region's, up to the target box's size (`--max-width`,
  `--max-height`, 512 px by default; 4096 takes a region whole), placed over the region's box or beside the page (`reference_offsets`;
  `diffu_page.draw.line_samples.plan_region_crops`). A window's crop comes from its sibling window; a whole page's from
  its sample page with `--pages-from-sample` (its own other regions are mostly page numbers and headings).
  `diffu_page.data.region_crop_pairs` plans and cuts them on the CPU from a finished cache and its set's `scanned/`
  records, leaving out (counted) entries without a sample, with a hand change, or with no region to serve
  (`--windows-only` leaves out whole pages). `diffu-moss-cache-region-crops` encodes the crops beside the first cache's
  latents and prompts (sharded); `--keep-sample` keeps the whole sample too, `--paper-sample` takes its writing out
  (`diffu_moss.paper.paper_only`), `--ink-crops` encodes each crop as its writing on flat white
  (`diffu_moss.paper.ink_only`) and `--bind-prompt` names each crop in the prompt. `diffu-moss-train-ref --full
  --region-crops over|beside` trains on it, every crop at reference index 1 told apart by its offset
  (`region_crop_index: shared` in the checkpoint's `config.json`, which drawing reads).

      python -m diffu_page.data.region_crop_pairs --cache data_pages/cache_pages --out data_pages/crops_pages \
          --place over --max-width 4096 --max-height 4096 --pages-from-sample
      diffu-moss-cache-region-crops --cache data_pages/cache_pages --crops data_pages/crops_pages/region_crops.jsonl \
          --out data_pages/cache_pages_paper --keep-sample --paper-sample
      diffu-moss-train-ref --full --transformer $RUN/checkpoints/step_010257/transformer \
          --cache data_pages/cache_pages_paper --region-crops over --out runs/pages_sample/over --steps 1500

## Reference training (`diffu-moss-train-ref`, our own loop)

KohakuMossTrainer has no reference or editing training, so the sample page needs our own trainer.

- **Noise and loss**: MOSS-Image's own noise levels (KohakuMossTrainer's default sampler: the training grid j/1000, a
  truncated logit-normal of median 0.78, 1 % uniform), flow matching's loss over the drawn image's tokens, a validation
  loss per prompt form at the same noise. `--sigma-shift k` moves each drawn level to `k sigma / (1 + (k - 1) sigma)`
  (`train/sigmas.py`; under 1 towards the clean end, where letter strokes are decided); the validation stays at MOSS's
  levels, so runs compare.
- **A LoRA** (the default): rank 32, alpha 32, the 1715 hand LoRA's modules and optimizer (AdamW 1e-4, constant after
  50 warmup steps), the joint blocks checkpointed; `diffu-moss-export-ref` merges a checkpoint into the DiT for
  `diffu-moss-init`. The Old Swedish LoRA trained so on the sample-above DiT.

- **The full fine-tune** (`--full`, `train/full.py`): every weight of the DiT, by MOSS-Image's own recipe (its
  technical report, Appendix A.2 and Table 7): Muon on the joint blocks' weight matrices (`train/muon.py`: Nesterov
  momentum 0.95, 5 Newton-Schulz steps, matched to AdamW's RMS; the fused gated feed-forward `ffn_up_gate`
  orthogonalised half by half, as the report steps fused matrices) and AdamW on the rest (betas 0.9, 0.95), both at
  5e-5; weight decay 0.01 but none on biases, norms and embedders; the last block's q/k norm weights decayed towards
  one; gradients clipped at 1. The weights stay in float32, the forward runs in bfloat16 autocast, the joint blocks
  checkpointed. On one GB10 that is about 73 GB at the peak (20.3 GB of weights, 20.3 of gradients, 19.0 of Muon
  momentum, 2.6 of AdamW moments, ~8 of activations at a 1 MP target and a 0.5 MP reference, ~3 for CUDA);
  `--muon-momentum-dtype bfloat16` keeps Muon's momentum in bfloat16 (stepped in float32): 9.5 GB less. A checkpoint is
  the DiT itself in bfloat16 (`checkpoints/step_NNNNNN/transformer/`, which `diffu-moss-init --transformer` draws with,
  no merge), written file by file through a memory map of its own (torch's CPU allocator kept 10 GB of copies after
  they were freed); `--ema 0.9999` keeps an average of the weights (20 GB more) and `--save-state` the state a run
  resumes from (`--resume <checkpoint>`, ~42 GB), both off by default: the Spark holds neither. `--transformer` also
  takes a checkpoint's `transformer/`: a new run from its weights (give it another `--seed`, or it draws that run's
  samples and noise again). `--limit-pairs N` trains on the cache's first N pairs drawn with their reference, and
  `diffu-draw-pairs` draws them back beside their real pages: an overfit test. `--reference-place above` trains with
  the sample above the page ("Reference images"; with `--full` only, written into every checkpoint's `config.json`,
  so drawing reads it). `--decay-steps N --decay-to s` winds the learning rate down over the last N steps;
  `--stop-at` trains to a step, saves and stops with the schedule still the whole run's, so a chain of short jobs
  trains as one long job would; `--caption-dropout p --negative <embeddings>` replaces a share of the prompts by the
  negative prompt guidance draws against (2,000 steps to the empty prompt: lighter ink on held-out pages, darker on the
  Space's templates; not adopted).

      diffu-moss-train-ref --full --transformer $BASE/transformer --cache data_pages/cache_2mp \
          --val-cache data_pages/cache_2mp_val --out runs/moss_full/full --steps 500 --reference-place above
      diffu-moss-init --base $BASE --transformer runs/moss_full/full/checkpoints/step_000500/transformer \
          --out runs/moss/full

- **Prompts encoded in the step** (`--encode-text`, either kind): the frozen text encoder, loaded as the cache loads it
  (`train/cache.py`: `PromptEncoder`), encodes each sample's prompt in its step, the cached embeddings bit for bit, so
  the cache holds the latents alone (`--latents-only`). It costs the encoder's 16.8 GB on each GPU.
- **Several GPUs** (`train/distributed.py`, the full fine-tune launched by `torchrun`, one node or several): each joint
  block an FSDP2 unit, every float32 weight, gradient and optimizer state sharded over the ranks, the weights gathered
  in bfloat16 and the gradients reduced in float32; a step's `--samples-per-step` (a multiple of the ranks) shared out,
  every rank drawing every sample's noise as one process does; Muon gathers each matrix's update whole and
  orthogonalises it on every rank; the main rank writes the log and the same checkpoints. At world size 2 the tiny
  models train, score, checkpoint and resume exactly as at world size 1 (`tests/test_distributed.py`, gloo on the
  CPU). `--size-block 32` sorts each pass's samples by size inside blocks of 32 rounds, so a round's ranks hold
  samples of like size (a sharded round runs at the pace of its largest sample): 15.2 s a step against 19.1 at 2 MP
  on 8 A100s. `--replicas <nodes>` is HSDP, the DiT sharded within each node and only gradients crossing between
  them (2.8x the speed of 2 nodes on 8, at 32.7 GB a GPU). Measured on 8 A100 64 GB with `--ema`, every block
  checkpointed: about 20 GB a GPU and 11.6 s a step at 1 MP, 25 GB and 18.4 s at 2 MP.

      torchrun --standalone --nproc-per-node 4 -m diffu_moss.train.loop --full --transformer $BASE/transformer \
          --cache data_pages/cache_moss_pages --out runs/moss_pages_full/full --steps 500 --samples-per-step 8

## Distillation (`diffu-moss-distill`, `train/distill.py`)

A student is a LoRA of the fine-tuned DiT that draws a page in 8 steps without guidance: 8 DiT passes instead of the
100 of 50 guided steps. It is trained by on-policy distillation (the method and the DiffSynth-Studio settings it
follows are in the module's docstring):

1. The student draws from noise along its own 8 noise levels to one of them, without gradients: it is trained on the
   states it will meet when it draws, not on noised real pages.
2. From there the teacher (the DiT itself, `--teacher-steps 50` at `--guidance-scale`) draws on to the student's next
   level, and the straight line to where it arrives is the target.
3. The student's velocity is regressed onto that target; `--repulsion` also pushes it from the teacher's unguided
   velocity (it acts as more guidance: not used).

The cache gives the prompts, the sample pages and each page's size; no real page is drawn toward. The sample page goes
to the student and to both of the teacher's passes. `--negative` is the negative prompt's embeddings (a safetensors
file holding `prompt_embeds`). Under `torchrun` every rank holds teacher and student whole and the ranks sum their
gradients; `--stop-at` and `--resume latest` chain short jobs.

    torchrun --standalone --nproc-per-node 4 -m diffu_moss.train.distill --teacher models/dit/diffu-moss-above \
        --cache <cache> --negative <negative.safetensors> --out runs/distill/i --rank 128 --learning-rate 1e-4 \
        --steps 400 --samples-per-step 16 --guidance-scale 1.5 --matching 1.0

- **The LoRA** (default rank 64, learning rate 2e-5) adapts the reference LoRA's modules and the layers that read the
  noise level (`DISTILL_TARGETS`): a student steps much further from a level than its teacher does. A checkpoint is
  the LoRA with `distill.json`, which says how it is drawn (its teacher, its steps and shift, guidance 1).
- **Drawing a student**: its LoRA beside the teacher's weights, not merged (`student_of`). A short distillation's
  update is smaller than bfloat16's rounding step for most weights, and a merge into bfloat16 drops it there (the
  first student merged was paler and thinner). `cast_lora` casts the LoRA's own weights to bfloat16: left in the
  float32 they train in, PEFT casts every adapted layer's input to float32 and back, which added 73 % to a pass;
  cast, the same page 18-27 % faster a pass. A student trained at rank 128 and learning rate 1e-4 survives a merge
  (the same page, about a tenth sooner): the demo Space merges student i into a copy of the DiT for its fast mode.
- **`--swap s`**: that share of a run's samples take their sample page from another page of the cache (a layout and
  text with a look that is not its own, as a new page is drawn), logged as page<-donor.
- **`--matching w`** adds a distribution-matching term (DMD, arXiv 2311.18828; DMD2's 5 fake updates a step, arXiv
  2405.14867) to the regression, at weight `w` (0, the default: none, and a run draws, trains and checkpoints as
  before). The student's page at its step, `state - sigma * velocity`, is noised again to a level drawn uniformly in
  0.02-0.98, and the teacher (guided as it teaches, or at `--matching-guidance`) and a fake score give their
  velocity there; the page is pulled by `level * (real - fake)`, over its mean distance from the teacher's page
  (DMD's weighting), from where the fake score puts it toward where the teacher does. The fake score is a second
  LoRA on the teacher's own DiT (switched off for the teacher's passes, so no third copy of the DiT) with its own
  AdamW, trained by flow matching on the student's pages: after each student step it takes `--fake-updates` steps
  (default 5) on that step's pages at new levels and noise. `--fake-rank` and `--fake-learning-rate` default to
  `--rank` and `--learning-rate`. The sample page goes to both scores as to the student; the log adds `matching`
  (the unweighted term) and `fake_loss`; a checkpoint keeps the fake score in `fake_score/`, and `--resume` goes on
  from it. Cost a sample at 8 student steps against about 21 DiT passes today: 3 more without gradients and 5 fake
  updates of about 4 passes each, so about twice the step; memory about 5 GB more a GPU at rank 128 (the fake LoRA's
  1.3 GB in float32, its gradients and AdamW's two moments).
- **`--matching-whole`** matches the page the student draws from noise through all its steps (gradients through the
  last `--matching-grad-steps` of them), as published few-step distillations do; with `--matching-pull velocity`,
  `--matching-level-beta 2.5` (the matching level drawn from Beta(2.5, 1)), `--beta1 0`, one fake update a step and
  `--start <checkpoint>` (a student's LoRA as the start, its steps changed) it is student j's recipe.
- **The students that count** (MOSS_RUNS.md, "Distillation"): a student copies its teacher's ink, so the teacher's
  guidance decides it (a, d, e). **i** (e's recipe, rank 128, learning rate 1e-4, teacher guidance 1.5, 400 steps of 16,
  `--matching 1.0`) draws clean pages in 8 steps and is the Space's fast mode. **j** (from i, 4 steps, matching alone at
  learning rate 5e-6, teacher guidance 2, 600 steps) is the cleanest: 218 of 219 lines over three seeds. No student
  follows a sample's ink or hand better than the model itself.

## Jobs

Every GPU step goes through `jobs/spark_guard.sh` (one GPU job at a time on the DGX Spark, whose 128 GB are shared by
CPU and GPU).

- `jobs/moss/hpc_full.sbatch.example`: a Slurm template for the full fine-tune over several GPUs, the one the
  Leonardo runs' scripts follow ([MOSS_HPC.md](MOSS_HPC.md)).
- `jobs/moss/run_ref_pilot.sh`, `run_ref_full.sh`, `run_content_pilot.sh`: the first pilots on the Spark (a LoRA, a full
  fine-tune with its overfit test, and the 1 MP content pilot, before 7 Nov); kept as worked examples of the whole
  chain from caches to model directory, superseded as recipes (MOSS_RUNS.md, "Superseded runs").

## What keeps training and drawing consistent

The training reads a pair as drawing reads a crop: its prompt is compiled by `diffu_moss.layout_prompt` from the pair's
caption in the form drawing gives it (`diffu_moss.sample_caption`) and encoded by `MossTextEncoderStep` with the
components loaded as the page pipeline loads them, its latents by the reference encode step's functions, its sample
sized by the rule drawing reads from the model index (`diffu_page.draw.sample`, the same functions for the training
pairs and for `ReferenceGridStep`). `packages/page/tests/test_moss.py` checks a cached pair against the page pipeline's
encoding of the same crop and reference, bit for bit, that a trained pair drawn back (`diffu-draw-pairs`) is the crop
the page pipeline draws, and that `ReferenceGridStep` sizes a sample by its model's rule; `packages/moss/tests/
test_train.py` that `--encode-text` encodes what the cache holds and that the rule travels from a cache to the model
index.

## Hand LoRAs

In plain words: the scribe (MOSS-Image-Base) keeps one desk, and a hand LoRA is a small notebook of one archive's pen
habits that it opens when a page asks for that hand; the adapter is that notebook as a file of its own, so a new hand
is a new notebook, not a new scribe.

A hand LoRA teaches MOSS-Image-Base the handwriting of one collection (or of several, each chosen by the collection the
caption names): rank 32, alpha 32, on 265 linear layers of the DiT (each joint block's `q`, `k`, `v`, `o`,
`ffn_up_gate` and `ffn_down`, the text refiner's, the two embedders and the output layer). The hands train with
KohakuMossTrainer in its own environment (`~/Desktop/repos/kohakumoss`), on manifests whose captions the scratchpad's
`moss_prompt.layout_prompt` compiled: `diffu_moss.layout_prompt` compiles a crop plan's caption to the same string
(`packages/page/tests/test_moss.py`). The trainer's text caches are written with transformers' forward, one prompt a
call (`forward: hf`), as `MossTextEncoderStep` encodes; its latents (the VAE's mode, 2x2, batch-norm statistics)
matched ours at cosine 0.99998.

A hand is drawn from its adapter, loaded onto the one Base DiT at draw time, so a hand needs its 156 MB, not a 10 GB
DiT of its own. Four are published as PEFT LoRA adapters of the Base DiT (public, Apache-2.0):

| Adapter | Hand | Trained |
|---|---|---|
| [`Gabriel/diffu-moss-hand-pahlman`](https://huggingface.co/Gabriel/diffu-moss-hand-pahlman) | Carl Fredrik Påhlman's travel journals, 1825–1826 | 700 steps |
| [`Gabriel/diffu-moss-hand-landskapshandlingar`](https://huggingface.co/Gabriel/diffu-moss-hand-landskapshandlingar) | the landskapshandlingar provincial accounts | 700 steps |
| [`Gabriel/diffu-moss-hand-overstathallarambetet-1715`](https://huggingface.co/Gabriel/diffu-moss-hand-overstathallarambetet-1715) | the records of Överståthållarämbetet (its 1715 letter book) | 700 steps |
| [`Gabriel/diffu-moss-hand-eight`](https://huggingface.co/Gabriel/diffu-moss-hand-eight) | eight hands, each chosen by naming its collection | 2000 steps |

- **An adapter** (`diffu_moss/adapters.py`) is a folder of PEFT's two files: `adapter_config.json`, a `LoraConfig`
  (rank, alpha, the 265 modules by their names, the base: `OpenMOSS-Team/MOSS-Image-Base` at revision `85975793`), and
  `adapter_model.safetensors`, each module's `lora_A` and `lora_B` in bfloat16 under PEFT's `base_model.model.` prefix,
  its metadata saying where they came from (a KohakuMossTrainer LyCORIS export, and its step). PEFT loads it as any
  adapter (`PeftModel.from_pretrained(dit, folder)`, then `merge_and_unload()` to merge it).
- **Converting** a KohakuMossTrainer export (`lora/export/lora-lycoris.safetensors`: LyCORIS's kohya form, each
  module's `lora_down`, `lora_up` and `alpha` keyed by its name with dots as underscores) with
  `diffu-moss-convert-lora`: each key is looked up among the DiT's linear layers by their names with dots as
  underscores (never split on underscores, which the names hold), `lora_down` becomes `lora_A` and `lora_up`
  `lora_B` as stored, so `lora_alpha / r * lora_B @ lora_A` is each layer's change, exactly. Anything it cannot convert
  exactly is refused before a file is written: another LyCORIS algorithm (LoHa, LoKr, DoRA, rsLoRA's scale), a key
  that names no linear layer or two, a down and up of different ranks or of other widths than their layer, a missing
  tensor. Converted so, the four exports are the published folders, tensor for tensor (2 Nov).

      diffu-moss-convert-lora runs/moss_hand_pahlman/lora/export/lora-lycoris.safetensors \
          --out runs/moss_hand_pahlman/adapter

- **Drawing** with a hand: a model directory of the Base DiT (`diffu-moss-init --base $BASE --out runs/moss/base`),
  and the hand's adapter by `--lora hand=<folder>` (or as the `lora` of a style preset, `--styles`; a run of several
  hands draws them a pipeline at a time: [PIPELINE.md](PIPELINE.md)). Its caption names
  the collection as the hand trained on it (the page's style: provenance title and years). `--lora-scale` sets its
  strength (1: as trained). The adapter's layers compute their change in float32 beside the DiT's bfloat16;
  `--fuse-loras` merges them into the DiT's weights at load instead (no LoRA matmul a step), each weight rounded to
  bfloat16 once, as a merge in float32 rounds it: as KohakuMossTrainer merged the hands, whose merge checks give every
  kind of weight the change so rounded. MXFP8, an AOTInductor package and `--compile-blocks` rework the DiT's layers,
  so they take a hand only fused.

      hf download Gabriel/diffu-moss-hand-pahlman --local-dir models/adapters/pahlman
      jobs/spark_guard.sh --need-gb 50 --name pages -- uv run diffu-generate --model runs/moss/base \
          --templates page_a.xml --text-from text.txt --title "Carl Fredrik Påhlman's travel journals" \
          --years "1825–1826" --paper off-white --ink "dark brown" --lora hand=models/adapters/pahlman \
          --whole-page --out runs/pages_pahlman

  A LoRA of our reference training (`diffu-moss-train-ref`) is still merged into the DiT folder it draws with
  (`diffu-moss-export-ref`).
