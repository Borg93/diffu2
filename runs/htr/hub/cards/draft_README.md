---
license: other
license_name: openmdw-1.1
license_link: LICENSE
base_model: nvidia/Nemotron-3.5-Parse
tags:
  - nemotron_parse
  - dflash2
  - speculative-decoding
  - handwriting
  - htr
---

# diffu-nemotron-parse-htr-dflash2

**A draft model that makes [diffu-nemotron-parse-htr](https://huggingface.co/Gabriel/diffu-nemotron-parse-htr) decode faster in vLLM.** It proposes 16 tokens at a time and the reader verifies them in one pass (DFlash2 speculative decoding).

It is trained from the draft that ships with [NVIDIA Nemotron 3.5 Parse](https://huggingface.co/nvidia/Nemotron-3.5-Parse) and is not an official NVIDIA release. The same files are also in the reader's repository, in its `dflash2/` folder.

## Use

Download the reader; the draft comes with it. The draft is passed to vLLM as a **local folder**, not as a Hub name.

```bash
hf download Gabriel/diffu-nemotron-parse-htr --local-dir ./reader

PYTHONPATH=./reader/logitsprocs NO_REPEAT_NGRAM=10 vllm serve ./reader \
  --served-model-name nemotron-parse \
  --trust-remote-code \
  --logits-processors no_repeat_ngram:NoRepeatNGram \
  --speculative-config '{"method":"dflash","model":"./reader/dflash2","num_speculative_tokens":16}'
```

You need a vLLM build with native Nemotron 3.5 Parse and DFlash2 support (we used `0.33.0rc1.dev234`; NVIDIA validated `0.32.1rc1.dev505`). Requests are the same as without a draft: see the [reader's quick start](https://huggingface.co/Gabriel/diffu-nemotron-parse-htr#quick-start). The logits processor (`logitsprocs/no_repeat_ngram.py`, in the reader's download: no 10 output tokens twice) works with the draft; it replaced vLLM's built-in repetition detector on 11 Dec 2026, which cut pages with dot leaders short.

## Results

Measured on 9 Dec 2026 with the published reader, on its 200 test pages, on one NVIDIA RTX PRO 6000 Blackwell (96 GB) with nothing else on it. vLLM `0.33.0rc1.dev234`, bfloat16, greedy, a fresh server and a warm-up for each row, with the request of that time (vLLM's built-in repetition detector). Pages a second, with the median seconds a page in brackets:

| Pages in flight | No draft | Draft, 8 tokens | Draft, 16 tokens | Draft, 32 tokens |
|---|---|---|---|---|
| 1 | 1.13 (0.84 s) | 2.71 (0.34 s) | 2.99 (0.30 s) | **3.15 (0.29 s)** |
| 8 | 4.18 | 6.17 | 6.37 | **6.43** |
| 64 | 5.82 | 6.63 | **6.71** | 6.65 |

- **11 Dec 2026, with the reader's logits processor (today's quick start), 16 tokens:** 3.22 (0.29 s), 6.49 and 6.91 pages a second at 1, 8 and 64 pages in flight, against 1.15, 4.30 and 6.05 without a draft; 8.2 of 16 drafted tokens accepted a step. The processor costs no speed.
- One page at a time the draft makes reading 2.65 times faster at 16 drafted tokens, 2.8 times at 32. Under load the gain is about 1.15 times, because the image stage, not decoding, then sets the pace.
- 16 drafted tokens is a good setting everywhere; 32 is a little faster one page at a time.
- The reader accepts on average 8.6 of 16 drafted tokens a step (5.8 of 8, 10.2 of 32).
- Accuracy does not change: in these runs (the built-in repetition detector) CER on the 198 scored test pages is 6.96 to 7.09 % with or without the draft; with the logits processor it is 5.25 to 5.33 % without and 5.28 to 5.31 % with the draft (195 pages, 11 Dec 2026). Without a draft, reading 8 pages at a time instead of 1 already changes 70 of 200 greedy answers slightly (batch shapes); the draft changes no more than that (132 of 200 identical to one-at-a-time without a draft).

## Versions

- **9 Dec 2026 (this version).** Trained further on the published reader's own answers to 20,000 pages. Against the 8 Dec draft, measured in the same sweep: 8.6 against 7.9 tokens accepted of 16 and 2.99 against 2.94 pages a second one page at a time; 10.2 against 8.9 accepted and 3.15 against 2.78 pages a second at 32 tokens; equal under load (6.71 against 6.68 at 64 pages in flight).
- **8 Dec 2026.** Trained against the reader before its reinforcement-learning stage, on 4,000 pages. Still available in this repository's history.

## Training

Started from the 8 Dec draft, which was itself started from NVIDIA's DFlash2 draft (same configuration). Trained with NVIDIA NeMo AutoModel's DFlash2 recipe on 20,000 archive pages: 4,000 pages, one per volume, and 16,000 more drawn at random. Each sample is the page image, the prompt and the published reader's own greedy answer, with the reader's decoder states at layers 1, 4 and 8. Three epochs, learning rate 3e-4, position weights decaying with gamma 14 (of two arms, 7 and 14, the one that accepted more on 200 validation pages from other volumes).

## Limitations

- At high load, reading speed is limited mostly by the image stage (preprocessing and encoding), not by decoding, so a draft cannot give a large speed-up there.
- A draft can change a greedy answer slightly, because the reader then runs in different batch shapes, as batching does without a draft; the reader's published accuracy was measured without a draft.

## License

[OpenMDW License 1.1](LICENSE), the same as the base model and its draft. `LICENSE`, `THIRD_PARTY_NOTICES.md` and `TOKENIZER_ATTRIBUTION.md` are NVIDIA's and are included unchanged. What changed: the weights.
