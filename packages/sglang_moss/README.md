# diffu-sglang-moss

SGLang Diffusion's MOSS-Image (sglang 0.5.23, sgl-project/sglang#44325) drawing from a reference image, the sample
page, as our own pipeline (`diffu_moss`) does. An out-of-tree plugin: SGLang imports it in every process it starts
when `SGLANG_EXTERNAL_MODEL_PACKAGE=diffu_sglang_moss` is set. Nothing of SGLang's source is patched or copied; one
thing of it is replaced in the running process, three Triton kernels by twins made from SGLang's own functions
(`norms.py`).

- `dit.py`: `DiffuMOSSImageTransformer`, SGLang's `MOSSImageTransformer` whose forward also takes
  `reference_latents`: each reference's tokens after the prompt's, on the rotary reference axis at `k + 1`, modulated
  at timestep 0. Without references it is SGLang's forward. Its joint block runs SGLang's fused RMSNorm + modulation
  and gated residual on the two parts of the tokens that share a modulation.
- `precision.py`: the precision of the DiT's joint-block projections for the whole server,
  `DIFFU_SGLANG_DIT_PRECISION`: `bf16` (default, the DiT as loaded), `mxfp8` (`diffu_moss.mxfp8`'s OCP MXFP8,
  copied here; cuBLAS's block-scaled GEMM, Blackwell) or `convrot_int8` (an experiment of 4 Dec: SGLang's own ConvRot
  INT8 op, `sglang.kernels.ops.gemm.convrot_int8`, group 256; a GPU only, so no CPU test covers it; 44.8 s a page
  against 60.9 s, docs/INFERENCE.md section 13). SGLang refuses its own quantization for MOSS-Image, so
  `DiffuMOSSImageTransformer` swaps the six projections of every joint block after loading (`post_load_weights`);
  embedders, text refiner, time embedding, modulations, norms and the head stay bf16. A quantized DiT runs every
  request through the plugin's joint blocks. The input is quantized by plain ops, run as a small compiled function on
  a GPU; on CPU MXFP8 is emulated as `diffu_moss.mxfp8` does (SGLang draws bit for bit what our pipeline draws with
  `quantize_linears(transformer, DIT_LINEARS)`).
- `norms.py`: SGLang's three fused RMSNorm kernels of the DiT compiled once, not once a page size
  (`DIFFU_SGLANG_COMPILE_NORMS_ONCE`, `1` by default; `0` leaves SGLang's). SGLang compiles them with the number of
  rows as a constant, and the rows are a page's tokens: every page whose prompt length or size the kernel cache has
  not seen compiles them again in its first step, about 2 s a page, and a labelled run's pages are nearly all such
  pages. The twins are the same functions jitted with the rows passed at launch: the same bits and the same launch
  time on 40 shapes (`runs/htr/moss_bench/norm_twins_check.py`), 4 kernels compiled where SGLang's compiled 40.
  `DiffuMOSSImageTransformer` puts them in place after loading.
- `denoising.py`: the denoising stage with our guidance stop: a request's `guidance_stop` (1 by default) runs the
  conditional pass alone after that fraction of the steps and takes its prediction as it is, as our pipeline's guider
  (`stop`) does; not SGLang's `cfg_gate_step`, which reuses the last guidance difference.
- `reference.py`: the stage that VAE-encodes the request's reference (`image_path`) as `diffu_moss.latents` does,
  on its own 16-px grid, never resized; a DiT whose `transformer/export.json` does not say `takes_reference` is
  refused one.
- `pipeline.py`: the config (a second task, TI2I; the reference latents in both passes of guidance) and the pipeline,
  registered in the place of SGLang's `MOSSImagePipeline` by `__init__.py`.

It lives in its own environment, not the workspace's (SGLang pins diffusers 0.37 and transformers 5.19), so it is
not a workspace member. The model folder it loads is written by `diffu-moss-export-hf` (packages/moss). How to set
it up, serve, and run it inside Ray Data: [docs/INFERENCE.md](../../docs/INFERENCE.md), section 13.
