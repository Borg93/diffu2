---
title: Handwriting reader (WebGPU)
emoji: ✍️
colorFrom: yellow
colorTo: blue
sdk: static
pinned: false
header: mini
short_description: Read a handwritten page in the browser with ONNX on WebGPU
---

# Handwriting reader — ONNX on WebGPU

A fine-tune of `nvidia/Nemotron-3.5-Parse` for handwritten archive pages, exported to ONNX, running in the browser
with onnxruntime-web:

- Drop a page image. The page is preprocessed, encoded and read in a Web Worker; nothing is uploaded.
- The text is written beside the page while it is decoded, each block with its class and its box on the page.
- Packs: float16, or float16 vision with a 4-bit or 8-bit decoder. The pack downloads on first use (about 1 to
  1.4 GB) and is kept in the browser's cache.

Needs a browser with WebGPU and `shader-f16` (recent Chrome or Edge on a computer with a GPU). Without WebGPU the
page falls back to WebAssembly on the CPU, which takes minutes a page.
