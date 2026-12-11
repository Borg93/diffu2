# Serving the page reader fast

How to run the HTR reader ([Gabriel/diffu-nemotron-parse-htr](https://huggingface.co/Gabriel/diffu-nemotron-parse-htr),
a Nemotron 3.5 Parse fine-tune, with its DFlash2 draft) in vLLM for batch reading, with every setting that was
measured to help, and the ones that were measured not to. The plain quick start is on the model card; this page is
what we run ourselves. Every number is from one NVIDIA RTX PRO 6000 Blackwell Max-Q (96 GB, compute capability 12.0,
300 W) with nothing else on the card, a fresh server per row, 11 Dec 2026. The measurements and their history are in
[CURATION.md](CURATION.md), row E99 and its "Start here" notes.

## What you get

Pages a second, DFlash2 draft of 16 tokens, the no-repeat logits processor, greedy decoding.

| Setting | 200 test pages, 64 in flight | 2,000 pool pages, 128 in flight | Accuracy |
|---|---|---|---|
| Model card's quick start (vLLM 0.33 dev, nothing added) | 6.93 | | CER 5.3 % on the test pages |
| **Step 1: vLLM main + compiled encoder + FlashAttention 4 in the encoder** | 7.33 | 9.32 | the same reads' CER (5.27 to 5.36 %) |
| Step 2: + FP8 attention in the encoder | 8.25 | 10.34 | running text unchanged; tables not settled |
| Step 2b: + FP8 weights in the encoder's MLP layers | | 11.35 | running text level with the base |
| Step 3: + FP8 weights in all the encoder's linear layers | 9.43 | 12.08 | running text within noise, leaning worse; table pages less stable |

**Step 1 is what to run today.** Steps 2 and 3 are measured and described below, with what they cost; they are not
defaults yet (see "FP8 in the encoder").

Under load the image encoder takes about 80 % of the GPU's time (profile below), so the pace is set by the encoder:
that is where steps 1 to 3 act, and why decoder settings do not move the throughput.

## 1. The environment

The project's own vLLM environment (`packages/htr_train/envs/vllm`, a build of 29 Oct 2026) serves the reader and is
what the queued training jobs use. The fast set-up needs vLLM main of 11 Dec 2026 (commit `81444e56e`,
`0.35.0rc1.dev833`) in an environment of its own:

```bash
bash runs/htr/hub/vllm_main_env.sh            # builds /mnt/scratch/gabriel/envs/vllm_main
```

The script installs the wheel of that commit and FlashInfer's prebuilt kernels, and makes three repairs this driver
(580.196.07, CUDA 13.0) needs; each is explained at the top of the script. It needs the project's own environment to
exist (it borrows that build's FlashAttention 2 library).

## 2. Start the server

`runs/htr/parse_serve.sh` is the one launcher. Step 1:

```bash
GPU=2 PORT=8011 FRACTION=0.5 SEQS=128 DRAFT=16 \
VENV=/mnt/scratch/gabriel/envs/vllm_main COMPILE_ENC=1 ENC_FA4=4 FA4_CODE= \
bash runs/htr/parse_serve.sh /path/to/reader
```

`/path/to/reader` is a download of the model repository (`hf download Gabriel/diffu-nemotron-parse-htr --local-dir
...`); the draft is its `dflash2/` folder.

| Variable | Meaning |
|---|---|
| `GPU` | the card. The launcher refuses any card but 2 unless `BORROWED=1` (the other cards are other people's). |
| `FRACTION` | share of the card's memory for vLLM (`--gpu-memory-utilization`). 0.5 is enough for 128 pages in flight. |
| `SEQS` | pages decoding at once (`--max-num-seqs`). 64 saturates the test pages; 128 gives the pool's 9.3 pages a second. |
| `DRAFT` | DFlash2 draft length; 0 serves without the draft. 8, 16 and 32 read the same pages a second under load. |
| `VENV` | the vLLM environment. Unset: the project's own. |
| `COMPILE_ENC=1` | the encoder's layers through `torch.compile` (vLLM's `compile_mm_encoder`). The first start compiles for about a minute; the cache is kept per set of options. |
| `ENC_FA4=4` | our vLLM plug-in registers one attention class for the encoder (`runs/htr/hub/vllm_patches/encoder_attention_oot.py`, through vLLM's `CustomOp.register_oot`): FlashAttention 4 on this card, which vLLM itself picks on capability 10.x only. |
| `FA4_CODE=` | empty with vLLM main (the older build needs a folder of newer kernel code here). |
| `EXTRA` | more `vllm serve` options, split on spaces (the FP8 options below). |
| `NOREPEAT` | the no-repeat rule's length, 10 by default (`runs/htr/hub/logitsprocs/no_repeat_ngram.py`). |

What the launcher sets by itself, and why: `--mm-processor-cache-gb 0` (every page is sent once), no prefix caching,
`--async-scheduling`, decode CUDA graphs (`FULL_DECODE_ONLY`), `bfloat16`. The plug-in is loaded from
`runs/htr/hub/vllm_patches` on `PYTHONPATH`; with none of its variables set it touches nothing.

Check the start-up log for these three lines before trusting a number:

- `encoder attention runs FlashAttention 4 (SM120 forward; ...)` from the plug-in,
- `Backends selected for RadioMBartPrefixForCausalLM` with the kernels you asked for,
- no `Quantizing 0 layers` when a quantization option was given.

## 3. Send pages

One request a page, as on the model card (task prompt, `temperature` 0, `top_k` 1, `repetition_penalty` 1.0,
`max_tokens` 4000, `skip_special_tokens` false). Keep the server's slots full: as many requests in flight as `SEQS`.

```bash
# plain asyncio client: URL, folder of page images, output, pages in flight
uv run --with httpx python runs/htr/hub/speed_bench.py http://127.0.0.1:8011/v1 PAGES_DIR reads.jsonl 128

# the same read through Ray Data: the production's shape (several servers: URL,URL,...)
RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 uv run --with httpx python runs/htr/hub/ray_read.py http://127.0.0.1:8011/v1 PAGES_DIR reads.jsonl 128
```

Both write one row a page (`id`, `raw`, tokens, seconds, `finish_reason`) and a summary line with pages a second.

- **Ray Data costs nothing when one actor holds the in-flight window**: 9.27 / 9.31 pages a second through
  `ray_read.py` against 9.32 / 9.30 through the plain client (pool pages, 128 in flight).
- **Do not use `ray.data.llm`'s `HttpRequestProcessorConfig` for this**: in Ray 2.59 it sends a batch's requests one
  after the other (1 to 4 in flight), so the server idles. `ray_read.py` explains the shape that works: one actor,
  an `asyncio` semaphore of `IN_FLIGHT` a server, batches of `IN_FLIGHT` rows.
- The client side is light: at 128 in flight vLLM's engine uses 1.1 CPU cores, its API server 0.7, the client 0.1,
  and the GPU is at 100 % and 300 W throughout. More API server processes or CPU threads did not help.
- A page that ends with `finish_reason == "length"` is incomplete: read it again or set it aside.

## 4. FP8 in the encoder (measured, not on by default)

Both run the encoder's arithmetic in 8-bit floating point on the card's tensor cores. They need step 1's set-up.

**FP8 attention** (cuDNN's attention, static scales), +11 to +13 %:

```bash
EXTRA="--mm-encoder-attn-backend FLASHINFER --mm-encoder-attn-dtype fp8 --mm-encoder-fp8-scale-path /mnt/scratch/gabriel/htr/after_soak3/fp8_scales_pool.json"
```

- vLLM refuses FP8 encoder attention on capability 12.x; with cuDNN 9.24 it runs, and the plug-in (`ENC_FA4=4`)
  lets it start and builds cuDNN's input from the encoder's page boundaries.
- The scales must be static under `torch.compile`. The scale file was calibrated once on 2,000 pool pages: serve
  uncompiled with `--mm-encoder-attn-dtype fp8 --mm-encoder-fp8-scale-save-path FILE
  --mm-encoder-fp8-scale-save-every-wrap`, read the pages, stop (`runs/htr/hub/after_soak3.sh`, arm `cal`).
- Accuracy, 974 dev pages from held-out volumes: on the 954 pages without tables the CER moves by -0.01 points (95 %
  interval -0.05 to +0.03; two base servers differ by more), 151 pages read better and 148 worse. On the 20 table
  pages one page gets 68 edits worse and one 60 better in every run. Forcing the base's own tokens through it, the
  first choice changes on 0.33 % of tokens, never on a token the base gave more than 0.9.

**FP8 weights for the encoder's 108 linear layers** (quantized when the model loads), +12 % alone, +30 % together
with FP8 attention:

```bash
EXTRA="--quantization-config {\"targets\":{\"*model_encoder.encoder.layer.*\":\"fp8_per_tensor\"}} $EXTRA"
```

- The pattern must start with `*`: vLLM names layers with a leading dot here, and a pattern that matches nothing
  starts a server that quantizes nothing ("Quantizing 0 layers" in the log).
- Accuracy on the same dev pages, with FP8 attention, eight servers on two cards: without tables 4.02 to 4.06 %
  against 3.99 to 4.14 % for four base servers (inside the noise), but in every run more pages read worse than
  better (about 250 against 220). The first choice changes on 0.59 % of tokens.
- Table pages: a few of the 20 have two or three stable readings and small changes in the arithmetic move them from
  one to another. One page reads with 22, 86 or about 355 edits: the base gave 22 on one card and 86 on the other;
  all 108 layers in FP8 gave about 355 in six of eight runs. So FP8 weights on every layer make table pages less
  stable; 20 pages cannot say by how much.
- **The MLP layers only** (`"*model_encoder.encoder.layer.*.mlp.fc?"`, 54 layers) with FP8 attention: 9.6 pages a
  second on the dev pages (base 7.8, all layers 10.1), better and worse pages level (188 / 203 and 218 / 196), and
  the table page above stays at 22 or 84 edits. The safer half of the gain.
- The attention projections only (the other 54 layers) are level on running text too (191 / 199 and 186 / 193):
  each half alone is inside the noise, the lean shows with both.
- Per-channel scales (`fp8_per_channel`) are as fast as per-tensor and no better in accuracy.
- Refused by vLLM for this encoder: `mxfp8` (the MLP's width, 4,304, is not divisible by 32) and `fp8_per_block`
  on this driver (a CUDA toolchain error at start).

So: FP8 attention is safe for running text, and FP8 weights on the MLP layers add to it without a visible cost;
FP8 weights on every layer are the fastest and cost a little. None is the default until table pages are judged on
more than 20 pages.

## 5. Measured, no gain: do not spend time here

| Tried | Result |
|---|---|
| Draft length 8, 16, 32 at 128 in flight | 9.2, 9.3, 9.2 pages a second |
| Decode CUDA graphs sized for the load (`CG=seqs`) | 9.30 against 9.29 |
| Adaptive verification of the draft | vLLM refuses it for this model with both decoder backends |
| B12X decoder attention (the backend for this card family) | refused: head size 64 is not supported yet |
| FlashInfer decoder attention | does not start in this environment; the decoder's attention is 4 % of the GPU time |
| `--api-server-count 4`, 1 against 4 CPU threads | no change |
| Sending pages pre-rendered as tensors | page preparation is 0.7 CPU cores at full load; not the limit |

Where the GPU time goes under load (torch profiler, 48 pages at 16 in flight, 6.8 s): encoder attention 3.3 s, the
encoder's linear layers 1.9 s, its GELU and layer norms 0.3 s; the decoder's attention 0.26 s. With the encoder in
FP8 (5.3 s): attention 2.5 s, linear layers 1.0 s and 0.2 s for quantizing their inputs. What is left is the FP8
attention kernel itself: alone on the card it takes 48 ms a page for the 27 layers whatever the batch (5, 8 or 16
pages) and whatever length the pages are padded to (10,240 to 32,768 tokens gave the same time), about 270 TFLOPS.
On this card the next step is fewer encoder tokens a page or a second card, not another setting.

## 6. Checking a change before switching it on

Two servers with the same settings do not give the same reads (batching changes the arithmetic: 30 % of pages
differ somewhere), so a change is judged beside that noise, on pages with and without tables apart.

| Tool | What it answers |
|---|---|
| `runs/htr/hub/speed_norepeat.sh` | one row: a fresh server with the given options, the pages read, pages a second, CER on the test pages. `GPU`, `PORT`, `WIN`, `EXTRA`, `ENVX`, `CLIENT=ray_read` |
| `runs/htr/hub/pair_dev.py NAME=reads.jsonl ...` | the 974 dev pages page by page: identical reads, better, worse, CER change with an interval; give two base runs first |
| `runs/htr/rlvr/dev_without_tables.py NAME=reads.jsonl ...` | dev CER with table pages apart, and each table page |
| `runs/htr/hub/trace_compare.py` | forces one server's tokens through another (`--enable-trace-replay`) and compares the token probabilities: no sampling noise |
| `runs/htr/hub/profile_serve.sh` | torch profiler traces of a served read, one page at a time or under load |
| `VLLM_GPU_SYNC_CHECK=warn` | vLLM's own check for GPU-to-CPU stalls; none with the plug-in |

Rules that cost us a wrong number when broken:

- A fresh server for each row, arms in turn, pages the server has not seen, a card with nothing else on it, and
  numbers of one comparison from one card.
- The compile cache is per set of options (`parse_serve.sh` keys it by the plug-in mode and by `EXTRA`): with one
  shared cache a server ran the graph compiled for another attention kernel while logging the new one.
- Close a tmux window by exact name (`tmux kill-window -t session:=name`): without `=` tmux matches a prefix and
  can close another queue's server.
