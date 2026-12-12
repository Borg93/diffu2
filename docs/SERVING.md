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
| vLLM main + compiled encoder + FlashAttention 4 in the encoder (`FP8=0`) | 7.33 | 9.35 | the same (5.27 to 5.36 %) |
| + FP8 attention in the encoder (`FP8=attn`) | 8.25 | 10.34 | running text unchanged |
| **+ FP8 weights in the encoder's MLP layers (`FP8=mlp`, the default since 12 Dec)** | **8.98** | **11.35** | **running text level with the base** |
| + FP8 weights in all the encoder's linear layers (`FP8=all`) | 9.43 | 12.08 | running text 0.05 to 0.09 points worse than the default in four runs each (4.03 to 4.16 % against 3.98 to 4.00 %; base 4.00 to 4.13 %): not the default |

`runs/htr/parse_serve.sh` starts the bold row by itself. Pages with tables are read less steadily by every FP8 row
(see "FP8 in the encoder"); tables are meant for a table model of their own (CURATION E56), so the default is chosen
on running text.

Under load the image encoder takes about 80 % of the GPU's time (profile below), so the pace is set by the encoder:
that is where these settings act, and why decoder settings do not move the throughput.

## 1. The environment

The fast set-up runs on vLLM main of 11 Dec 2026 (commit `81444e56e`, `0.35.0rc1.dev833`) in an environment of its
own, beside the project's vLLM environment (`packages/htr_train/envs/vllm`, a build of 29 Oct 2026, which other jobs
use):

```bash
bash runs/htr/hub/vllm_main_env.sh            # builds /mnt/scratch/gabriel/envs/vllm_main
```

The script installs the wheel of that commit and FlashInfer's prebuilt kernels, and makes three repairs this driver
(580.196.07, CUDA 13.0) needs; each is explained at the top of the script. It needs the project's own environment to
exist (it borrows that build's FlashAttention 2 library). Without the new environment the launcher falls back to the
project's and serves the reader plain, as the model card's quick start does.

## 2. Start the server

`runs/htr/parse_serve.sh` is the one launcher, and its defaults are the fast set-up:

```bash
GPU=2 PORT=8011 FRACTION=0.5 SEQS=128 bash runs/htr/parse_serve.sh /path/to/reader
```

`/path/to/reader` is a download of the model repository (`hf download Gabriel/diffu-nemotron-parse-htr --local-dir
...`): the draft is its `dflash2/` folder and the FP8 scales its `fp8_encoder_scales.json`. Its first line says what
it chose: `parse_serve: <environment>, compiled encoder 1, encoder attention class 4, FP8 in the encoder: mlp`.

| Variable | Meaning |
|---|---|
| `GPU` | the card. The launcher refuses any card but 2 unless `BORROWED=1` (the other cards are other people's). |
| `FRACTION` | share of the card's memory for vLLM (`--gpu-memory-utilization`). 0.5 is enough for 128 pages in flight. |
| `SEQS` | pages decoding at once (`--max-num-seqs`). 64 saturates the test pages; 128 is what the pool figures use. The decode CUDA graphs are sized from it. |
| `DRAFT` | DFlash2 draft length, 16 by default; 0 serves without the draft. 8, 16 and 32 read the same pages a second under load. |
| `FP8` | `mlp` (default), `attn`, `all` or `0`: the rows of the table above. It needs FP8 scales for the checkpoint (`SCALES`, by default `MODEL/fp8_encoder_scales.json`); a checkpoint without them is calibrated first (`CALIBRATE=0`: served without FP8 instead). |
| `COMPILE_ENC` | 1: the encoder's layers through `torch.compile` (vLLM's `compile_mm_encoder`). The first start compiles for about a minute; the cache is kept per set of options. 0 turns it off. |
| `ENC_FA4` | 4: our vLLM plug-in registers one attention class for the encoder (`runs/htr/hub/vllm_patches/encoder_attention_oot.py`, through vLLM's `CustomOp.register_oot`): FlashAttention 4 on this card (vLLM itself picks it on capability 10.x only), and cuDNN's attention fed from the encoder's page bounds, which FP8 attention runs on. 0: vLLM as it is. |
| `VENV` | another vLLM environment. |
| `EXTRA` | more `vllm serve` options, split on spaces. Encoder attention or quantization options given here replace the launcher's FP8 choice. |
| `NOREPEAT` | the no-repeat rule's length, 10 by default (`runs/htr/hub/logitsprocs/no_repeat_ngram.py`). |

What the launcher sets by itself, and why: `--mm-processor-cache-gb 0` (every page is sent once), no prefix caching,
`--async-scheduling`, decode CUDA graphs (`FULL_DECODE_ONLY`), `bfloat16`. The plug-in is loaded from
`runs/htr/hub/vllm_patches` on `PYTHONPATH`; with `ENC_FA4` unset it touches nothing.

Check the start-up log for these lines before trusting a number:

- `encoder attention runs cuDNN (FP8)` (or `FlashAttention 4 (SM120 forward, registered class)` with `FP8=0`),
- `Quantizing 54 layers` with `FP8=mlp` (108 with `all`), never `Quantizing 0 layers`,
- `Backends selected for RadioMBartPrefixForCausalLM` with the kernels you asked for.

**A new checkpoint** (a fine-tune) needs its own scales before FP8 is on for it. The launcher makes them by itself
the first time it serves a folder without `fp8_encoder_scales.json`: a server of its own reads 2,000 pool pages with
dynamic FP8 scales and vLLM saves what it settled on, about five minutes, once a checkpoint; then the real server
starts. If that fails the checkpoint is served without FP8, and `CALIBRATE=0` skips it. By hand:

```bash
GPU=2 bash runs/htr/hub/fp8_calibrate.sh /path/to/checkpoint      # writes fp8_encoder_scales.json into the folder
```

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

- **Ray Data costs nothing when one actor holds a server's in-flight window**: 9.27 / 9.31 pages a second through
  `ray_read.py` against 9.32 / 9.30 through the plain client (pool pages, 128 in flight).
- **A second card doubles it**: two servers (one a card, `FRACTION` 0.5 each) behind one feed read 22.64 / 22.42
  pages a second against 11.32 / 11.23 for one card (2,000 pool pages, 128 in flight a server, the default setting;
  `runs/htr/hub/two_cards.sh`). `ray_read.py` starts one actor a server, each with its own connection pool and its
  own block of pages; one actor for both servers failed with dropped connections.
- **Do not use `ray.data.llm`'s `HttpRequestProcessorConfig` for this**: in Ray 2.59 it sends a batch's requests one
  after the other (1 to 4 in flight), so the server idles. `ray_read.py` explains the shape that works: one actor a server,
  an `asyncio` semaphore of `IN_FLIGHT` a server, batches of `IN_FLIGHT` rows.
- The client side is light: at 128 in flight vLLM's engine uses 1.1 CPU cores, its API server 0.7, the client 0.1,
  and the GPU is at 100 % and 300 W throughout. More API server processes or CPU threads did not help.
- A page that ends with `finish_reason == "length"` is incomplete: read it again or set it aside.

## 4. FP8 in the encoder: what the default is made of

Both parts run the encoder's arithmetic in 8-bit floating point on the card's tensor cores.

**FP8 attention** (cuDNN's attention, static scales), +11 to +13 % alone. The launcher adds
`--mm-encoder-attn-backend FLASHINFER --mm-encoder-attn-dtype fp8 --mm-encoder-fp8-scale-path SCALES`.

- vLLM refuses FP8 encoder attention on capability 12.x; with cuDNN 9.24 it runs, and the plug-in lets it start and
  builds cuDNN's input from the encoder's page boundaries.
- The scales must be static under `torch.compile`; `fp8_calibrate.sh` makes them (dynamic FP8 on 2,000 pool pages,
  vLLM saves the scales it settled on).
- Accuracy, 974 dev pages from held-out volumes: on the 954 pages without tables the CER moves by -0.01 points (95 %
  interval -0.05 to +0.03; two base servers differ by more), 151 pages read better and 148 worse. Forcing the base's
  own tokens through it, the first choice changes on 0.33 % of tokens, never on a token the base gave more than 0.9.

**FP8 weights for the encoder's linear layers** (quantized when the model loads). The launcher adds
`--quantization-config {"targets":{"*model_encoder.encoder.layer.*.mlp.fc?":"fp8_per_tensor"}}` (`FP8=mlp`: the
MLP's 54 layers) or the pattern `*model_encoder.encoder.layer.*` (`FP8=all`: all 108).

- The pattern must start with `*`: vLLM names layers with a leading dot here, and a pattern that matches nothing
  starts a server that quantizes nothing ("Quantizing 0 layers" in the log).
- **MLP layers, with FP8 attention (the default):** on the dev pages without tables 4.02 and 4.00 % against 4.01 and
  4.14 % for two base servers, better and worse pages level (188 / 203 and 218 / 196).
- **All layers:** 4.02 to 4.06 % against 3.99 to 4.14 % for four base servers (inside the noise), but in every one of
  eight runs more pages read worse than better (about 250 against 220). Each half of the layers alone is level; the
  lean shows with both. The first choice changes on 0.59 % of tokens.
- **Table pages:** a few of the 20 dev pages with tables have two or three stable readings and small changes in the
  arithmetic move them from one to another. One page reads with 22, 86 or about 355 edits: the base gave 22 on one
  card and 86 on the other, all 108 layers in FP8 gave about 355 in six of eight runs, the MLP layers 84 and 22.
  Twenty pages cannot say more; pages with tables belong to a table model.
- Per-channel scales (`fp8_per_channel`) are as fast as per-tensor and no better in accuracy. Refused by vLLM for
  this encoder: `mxfp8` (the MLP's width, 4,304, is not divisible by 32) and `fp8_per_block` on this driver (a CUDA
  toolchain error at start).

## 5. Measured, no gain: do not spend time here

| Tried | Result |
|---|---|
| Draft length 8, 16, 32 at 128 in flight | 9.2, 9.3, 9.2 pages a second |
| Another kernel for the FP8 linear layers (`--linear-backend`) | `cutlass` (picked by default) 11.37 / 11.31, `torch` 10.93 / 10.86, `humming` 10.30 / 10.26 pages a second; `flashinfer_cutlass` does not start (it needs per-tensor activation scales, the online scheme gives per-token ones on this card) |
| Decode CUDA graphs sized for the load in place of a fixed list | 9.30 against 9.29 (kept: it follows `SEQS` and `DRAFT`) |
| Adaptive verification of the draft | vLLM refuses it for this model with both decoder backends |
| B12X decoder attention (the backend for this card family) | refused: head size 64 is not supported yet |
| FlashInfer decoder attention | does not start in this environment; the decoder's attention is 4 % of the GPU time |
| `--api-server-count 4`, 1 against 4 CPU threads | no change |
| Sending pages pre-rendered as tensors | page preparation is 0.7 CPU cores at full load; not the limit |

Where the GPU time goes under the production's load (torch profiler, 640 pool pages at 128 in flight, read with
`runs/htr/hub/trace_kernels.py`):

| | default (FP8 attention + MLP) | `FP8=0` |
|---|---|---|
| a GPU kernel is running | 98.9 % of 55.7 s | 99.1 % of 67.7 s |
| encoder attention | 46.1 % (cuDNN FP8) | 50.2 % (FlashAttention 4) |
| encoder matrix products | 14.3 % FP8 (MLP) + 19.3 % bf16 (attention projections) | 36.5 % bf16 |
| GELU, layer norms, residuals, quantizing to FP8 | 10.7 % (6.0 s; quantizing is about 2.2 s of it) | 5.5 % (3.7 s) |
| decoder attention | 4.7 % | 3.9 % |
| gaps over 1 ms, memory copies | 0.12 s, 0.18 s | 0.14 s, 0.18 s |

The card is GPU-bound in the encoder; nothing waits on the CPU. What is left is the FP8 attention kernel itself:
alone on the card it takes 48 ms a page for the 27 layers whatever the batch (5, 8 or 16 pages) and whatever length
the pages are padded to (10,240 to 32,768 tokens gave the same time), about 270 TFLOPS. The Hub's FlashAttention 4
kernel (`kernels-community/flash-attn4`) times the same as vLLM's own copy (63.5 against 63.6 ms a page).

How much of the tensor cores that is (12 Dec, `tensor_core_sustained.py`, sustained under the 300 W cap): the
card's best matrix product is 265 TFLOPS in bf16 and 510 in FP8; at the encoder's shapes 225 to 233 in bf16 and
357 to 399 in FP8. In the served run of the table above the encoder's kernels deliver about:

| Part | Rate delivered | Of the card's FP8 best (510) |
|---|---|---|
| FP8 attention (cuDNN), 46 % of the time | 270 (alone on the card) to about 300 TFLOPS (from the trace) | 53 to 60 % |
| FP8 MLP products, 14 % | about 400 TFLOPS | about 80 % (the shape's own limit) |
| bf16 attention projections, 19 % | about 170 TFLOPS | about 35 % (65 % of the bf16 best) |
| the whole run, everything counted | about 235 TFLOPS | about 46 % |

Without FP8 the same run delivers about 195 TFLOPS, 74 % of the bf16 best. So the 8-bit default uses the tensor
cores at a higher rate but leaves more of their 8-bit capacity unused; the largest unused part is in the attention
kernel, which is NVIDIA's (cuDNN) and has no faster 8-bit alternative in vLLM today.


On this card the next step is fewer encoder tokens a page or a second card, not another setting.

## 6. Checking a change before switching it on

Two servers with the same settings do not give the same reads (batching changes the arithmetic: 30 % of pages
differ somewhere), so a change is judged beside that noise, on pages with and without tables apart.

| Tool | What it answers |
|---|---|
| `runs/htr/hub/speed_norepeat.sh` | rows of a fresh server each, the pages read, pages a second, CER on the test pages. The launcher's variables (`FP8=0` for a base row, `EXTRA`), `GPU`, `PORT`, `WIN`, `RULES`, `DRAFTS`, `CONCS`, `PAGES`, `OUT`, `CLIENT=ray_read` |
| `runs/htr/hub/pair_dev.py NAME=reads.jsonl ...` | the 974 dev pages page by page: identical reads, better, worse, CER change with an interval; give two base runs first |
| `runs/htr/rlvr/dev_without_tables.py NAME=reads.jsonl ...` | dev CER with table pages apart, and each table page |
| `runs/htr/hub/trace_compare.py` | forces one server's tokens through another (`--enable-trace-replay`) and compares the token probabilities: no sampling noise |
| `runs/htr/hub/profile_serve.sh` | torch profiler traces of a served read, one page at a time or under load (`PAGES`, `CONC`, `SRC`) |
| `runs/htr/hub/trace_kernels.py TRACE...` | reads those traces: share of the time a GPU kernel runs, the top kernels, gaps, memory copies |
| `runs/htr/hub/bench_serve.sh`, `bench_table.py` | vLLM's own `vllm bench serve` on the test pages: throughput, time to the first token, time per token (64 in flight: default 8.81 / 8.77 pages a second against 7.22 / 7.17 without FP8, +22 %, as our client's 8.98 against 7.33) |
| `runs/htr/hub/bench_encoder.sh` | vLLM's `bench mm-processor`: CPU preprocessing and the encoder's forward pass alone |
| `runs/htr/hub/encoder_kernels.py`, `tensor_core_sustained.py` | the encoder's attention and matrix-product kernels alone at the reader's shapes, against the card's tensor-core peak |
| `runs/htr/hub/prod_soak.sh` | a long read in the production's shape (pool pages, 128 in flight) with utilization, power and clock logged |
| `runs/htr/hub/two_cards.sh` | two servers on two cards behind one Ray feed against one card alone |
| `runs/htr/hub/test_no_repeat.py` | the no-repeat rule against Transformers' own, and its cost a step |
| `VLLM_GPU_SYNC_CHECK=warn` | vLLM's own check for GPU-to-CPU stalls; none with the plug-in |

Rules that cost us a wrong number when broken:

- A fresh server for each row, arms in turn, pages the server has not seen, a card with nothing else on it, and
  numbers of one comparison from one card.
- The compile cache is per set of options (`parse_serve.sh` keys it by the plug-in mode and by `EXTRA`): with one
  shared cache a server ran the graph compiled for another attention kernel while logging the new one.
- Close a tmux window by exact name (`tmux kill-window -t session:=name`): without `=` tmux matches a prefix and
  can close another queue's server.
