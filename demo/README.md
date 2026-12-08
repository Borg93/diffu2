# Handwriting reader in the browser (demo)

Our handwriting reader (the ONNX export of the fine-tuned Nemotron-3.5-Parse: `vision_encoder`, `embed_tokens`,
`decoder_model_merged`) run by onnxruntime-web on WebGPU, in a Web Worker. SvelteKit (static) + Svelte 5 + bun.

- `src/lib/reader/`: `preprocess.ts` (the processor's resize and normalisation), `runner.ts` (the three graphs and
  the decoding loop), `answer.ts` (blocks and boxes), `download.ts` (parallel and range-chunked downloads, the
  copy kept in the browser), `reader.worker.ts` (sessions, provider choice, warm-up), `reader.svelte.ts` (the
  page's handle on the worker); `src/routes/+page.svelte` the page; `static/examples/` three test pages.
- `scripts/serve.mjs`: the static server, 127.0.0.1:8765. `/` is `build/`, `/packs/<pack>/` is
  `/mnt/scratch/gabriel/htr/onnx_1207/<pack>/` (`HTR_PACKS`), `/model/` the tokenizer files (`HTR_MODEL`).
  It sends the COOP/COEP headers (WASM threads) and answers HEAD and range requests.
- The packs are made by `runs/htr/onnx/export_onnx.py` and `make_packs.py`.

## Run it

```sh
bun install
bun run build
bun scripts/serve.mjs                    # on the server; PORT=... to change the port
ssh -L 8765:127.0.0.1:8765 <server>      # on your laptop
```

Open `http://localhost:8765` in Chrome (or Edge). The look is an archive reading room: a dark desk, the page under
a warm lamp, the transcription on paper. The model starts loading as the page opens; a call slip at the bottom
left shows the real download (MB of MB, MB/s), then "The archivist is taking a seat…" while the sessions are made
and warmed up. One layout for every state: the page on the left, the text on the right. Before a page is chosen,
the left column holds a dropzone, a "From Riksarkivet" field and three example pages; click one, or drop or choose
an image, and it is read at once (after the load, if that is still going).

Every motion follows the worker's real phase, not "an image is chosen":

- Model still loading with a page chosen: the page lies still and dimmed, the line under the header says "Waiting
  for the model · 412 of 1,410 MB", the paper stays empty.
- Vision encoder running (one long call with no progress inside): a lamp band sweeps down the page, faint
  glyph-like strokes shimmer over its line areas (found from the image's own row darkness, not from the model),
  faint lines wait on the paper, and the header line shows a clock and, after a first page, the usual time; no
  made-up percentage.
- Tokens coming: the text streams with a caret, the newest word flickers through look-alike letters (110 ms, at
  most 150), a block that finishes settles once from look-alike letters to its text, each finished block gets an
  ink-stroke rectangle (the newest one breathes), and a loupe rests on the block being written (its top-left corner
  plus about 2.5 % of the page per 50 characters: an estimate, since the model gives only corners). The lens may
  hang over the page's edge but stays whole inside the column.
- Done: a "Transcribed · N s" stamp on the paper.
- Motion is stepped to at most 30 changes a second; with `prefers-reduced-motion` there is no sweep, shimmer,
  flicker, ink animation or loupe glide.
- The model gives one rectangle per block (top-left and bottom-right corners and a class), not polygons, not
  lines. Hovering or clicking a block links its text and its rectangle.
- When done: Copy text; download as .txt, JSON (with boxes), ALTO XML 4.4 or PAGE XML 2019; Read another page.
  In ALTO each block is a TextBlock with its box and its class (as a tag), each line of its text a TextLine
  without coordinates, each word a String; in PAGE each block is a TextRegion with its box, its class
  (`custom="structure {type:…}"`) and its text as the region's TextEquiv (PAGE's TextLine needs coordinates,
  which the model does not give). Errors show in a card with Retry; a page too large for the GPU's buffers offers
  to read it scaled down. After 30 s without news the line under the header says so and in which step; Stop
  cancels a read.
- From Riksarkivet: paste an image id (`R0001203`, `R0001203_00012`), a bildvisning link or a IIIF link and the
  volume's IIIF manifest lists its pages as thumbnails (or the named page opens at once); the chosen page is fetched
  at about 2048 px on its long side (`/full/!2048,2048/0/default.jpg`), not the full scan. A reference code (e.g.
  `SE/RA/310187/1`) is looked up through OAI-PMH first, straight from the browser: `oai-pmh.riksarkivet.se` did
  not answer from this server's network (its DNS gives a private address), so that path gives up after 20 s with
  an error naming the host and pointing to image ids and links. `lbiiif.riksarkivet.se` sends CORS headers;
  `scripts/serve.mjs` also has `/ra-proxy/<host>/…` for the image server only as a fallback (`RA_PROXY=0` turns it
  off). Ported from AI-Riksarkivet/ra-atr (Apache-2.0), like the exports, the storage request and the language
  switch.
- Swedish or English (switch top right); Swedish by default when the browser asks for it, the choice kept.
- Before the model is kept in the browser, the page asks for persistent storage (`navigator.storage.persist()`),
  so the browser does not evict the 1.4 GB; Details shows the storage used and allowed and whether it is kept.
- A page wider than 1.2 x its height gets a note (the model was trained on single pages) and "left half / right
  half" buttons.
- Details (top right): model version, CPU or GPU, page size (as it is, or 1536 / 1280 px: faster, accuracy not
  measured; at 1280 px the short example came out as a Table instead of Text), the adapter's name, `shader-f16`,
  `maxStorageBufferBindingSize`, which provider each session got, "Keep the model in this browser", "Clear cached
  model", and Timings as text with a Copy button (load, per-session download and creation, warm-up, preprocess,
  vision, first token, tokens/s, and per decoding step the time inside `session.run` and outside it). A quiet
  banner says when the model runs on the CPU or a software GPU.

Downloads: the six files of a pack at once, each large file in 32 MB range requests, six at a time over all files,
into one buffer each, which goes to onnxruntime-web as bytes (model and `externalData`). The files are kept in the
browser's Origin Private File System, named by pack, file and size; the next load asks the server only for the
sizes (six HEAD requests) and reads the rest from disk. Through one `ssh -L` tunnel all connections share one TCP
stream, so the parallel requests gain little there; from a CDN or the Hub they should gain a lot. All of a pack's
bytes are in the worker's memory at the peak of a load (1.4 GB for fp16).

URL parameters (also used by the checks): `pack=fp16|fp16_g4|q8|q4|q8v|fp32_web`,
`backend=auto|webgpu|wasm|webgpu-software`, `cpu=vision,embed,decoder` (keep those graphs on the CPU), `side=<px>`,
`max=<new tokens>`, `cache=0`, `verbose=1`, `autoload=1`.

Packs: `fp16` (default) and `fp16_g4` (the same, the vision attention four heads at a time: about half the vision
nodes, four times its largest buffer) and `q8`/`q4` (float16 vision; 8/4-bit decoder) need `shader-f16` on
WebGPU; `fp32_web` needs none; `q8v` has an 8-bit vision encoder. With `backend=auto` a graph the adapter cannot
run falls back to WASM (CPU).

## Checks

```sh
bun run check && bun run lint && bun run fmt:check
CUDA_VISIBLE_DEVICES="" /mnt/scratch/gabriel/envs/onnx_parse/bin/python test/reference.py ...   # see its header
bun run test:node -- --ref /mnt/scratch/gabriel/htr/onnx_1207/webtest/ref   # step A: Node, no browser
e2e/step_b.sh [check ...]                 # step B: token ids in headless Chromium, in a container without GPU
e2e/docker.sh status-watch.mjs pack=fp16 example=0 side=1280 reload=1   # the status line over time, the cache
e2e/docker.sh ui-shots.mjs example=2 side=1024   # empty, loading with a page, vision, reading, done, Details
NETWORK=bridge e2e/docker.sh ra-check.mjs       # Swedish UI, a Riksarkivet volume, a read, ALTO/PAGE exports
```

`test/reference.py` writes the Python ONNX runner's tensors and token ids; the others compare against them. The
browser checks run only inside `e2e/docker.sh`'s container (no `--gpus`, no `--privileged`; `e2e/browser.mjs`
refuses elsewhere): its only WebGPU adapter is SwiftShader, software, so timings there say nothing about speed.
Results go to `/mnt/scratch/gabriel/htr/onnx_1207/webtest/` (`<check>.json`, `.log`, `.png`).

## What is verified, what is not

Verified (8 December, headless Chromium 159 in the GPU-less container; the adapter there is SwiftShader, software,
no `shader-f16`, `maxStorageBufferBindingSize` 1024 MiB; onnxruntime-web 1.31.1):

- Preprocessing in JavaScript equals the Python processor exactly on 6 images (Node, step A); the browser's JPEG
  and PNG decoding gives Pillow's pixels (SHA-256 equal).
- Token ids equal the Python ONNX runner's on a 512 x 384 crop (70 tokens) for: `fp32_web` with all three graphs
  on WebGPU; `q8` with the decoder on WebGPU; `q4` with the decoder and the 4-bit token table on WebGPU; `fp16` on
  WASM. Rechecked after the download, warm-up and streaming changes (q4 on WebGPU, fp16 on WASM).
- `fp16` on WebGPU cannot be tested there: session creation fails with "Program Transpose requires f16 but the
  device does not support it" (the software adapter has no `shader-f16`).
- Block rectangles in pixels equal the model folder's `postprocess_document(raw, image_size=...)` on three pages
  (largest difference 0 px).
- `fp16_g4` (vision attention four heads at a time; 2,030 nodes instead of 3,866, MatMul 327 instead of 975,
  Slice 325 instead of 1,297, Softmax 108 instead of 432): the float32 export gives the PyTorch model's tokens on 3
  dev pages (300, 286, 300 tokens, identical); the fp16 pack's vision cosine and first-token agreement with
  float32 equal fp16's (0.99999 / same first token on 3 pages).
- A second load reads all six files from the browser's storage: only six HEAD requests reach the server.

Not verified: anything on a real GPU. Speed on WebGPU, `shader-f16` graphs on WebGPU, `fp16_g4` in a browser, and
whether the warm-up removes the shader compilation from the first page can only be measured in Chrome on a GPU
(the Timings text in Details is there for that). Timings in the container are software rendering and mean
nothing.
