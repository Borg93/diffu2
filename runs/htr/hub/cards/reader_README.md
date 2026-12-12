---
license: other
license_name: openmdw-1.1
license_link: LICENSE
base_model: nvidia/Nemotron-3.5-Parse
base_model_relation: finetune
pipeline_tag: image-text-to-text
library_name: transformers
language:
  - sv
tags:
  - nemotron_parse
  - handwriting
  - historical-documents
  - archives
  - htr
  - ocr
---

# diffu-nemotron-parse-htr

**Reads whole pages of Swedish handwritten archive records.** Give it the image of one page and it returns the page's text in reading order, with a bounding box and a class for every block.

It is a fine-tune of [NVIDIA Nemotron 3.5 Parse](https://huggingface.co/nvidia/Nemotron-3.5-Parse) (0.63 B parameters) and the page reader of the [diffu](https://github.com/Borg93/diffu2) project. It is not an official NVIDIA release.

- **4.55 % character error rate** on 974 pages from volumes it never saw in training, 5.23 % on the test pages.
- **Runs in Transformers or vLLM**, exactly like the base model.
- **A draft model for faster decoding** is included in [`dflash2/`](dflash2/README.md).
- **An ONNX export** (float16, 1.4 GB) is in [`onnx/`](onnx/README.md); it scores 5.20 % on the same test pages.

[Quick start](#quick-start) · [Output format](#output-format) · [Results](#results) · [Training](#training) · [Limitations](#limitations)

## Quick start

The model takes **one page per image**, in RGB. Cut a two-page opening at its fold first.

The prompt is always the same:

```python
TASK_PROMPT = "</s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>"
```

### Transformers

```bash
pip install transformers torchvision timm
```

```python
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

MODEL = "Gabriel/diffu-nemotron-parse-htr"
TASK_PROMPT = "</s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>"

processor = AutoProcessor.from_pretrained(MODEL, trust_remote_code=True)
model = AutoModel.from_pretrained(MODEL, trust_remote_code=True, dtype=torch.bfloat16).to("cuda").eval()

image = Image.open("page.jpg").convert("RGB")
inputs = processor(images=[image], text=TASK_PROMPT, return_tensors="pt", add_special_tokens=False).to("cuda")

with torch.inference_mode():
    output_ids = model.generate(**inputs, max_new_tokens=4000, no_repeat_ngram_size=10)

raw_output = processor.batch_decode(output_ids, skip_special_tokens=False)[0].split(TASK_PROMPT, 1)[-1]
print(raw_output)
```

`no_repeat_ngram_size=10` stops the model from repeating itself on long lists. The results below were measured with these settings.

### vLLM

For many pages, serve the model. You need a vLLM build with native Nemotron 3.5 Parse support: we used `0.33.0rc1.dev234`, NVIDIA validated `0.32.1rc1.dev505`. The released vLLM 0.26.0 does not have it.

```bash
hf download Gabriel/diffu-nemotron-parse-htr --local-dir ./reader

PYTHONPATH=./reader/logitsprocs NO_REPEAT_NGRAM=10 vllm serve ./reader \
  --served-model-name nemotron-parse \
  --trust-remote-code \
  --mm-processor-cache-gb 0 \
  --logits-processors no_repeat_ngram:NoRepeatNGram
```

`--mm-processor-cache-gb 0` turns off vLLM's cache of preprocessed images: when every page is sent once it only costs time (3.5 against 3.3 pages a second one at a time).

`logitsprocs/no_repeat_ngram.py` comes with the download. It is a vLLM logits processor with one rule: no 10 output tokens twice in an answer (Transformers' `no_repeat_ngram_size=10`). It keeps the reader from staying in a row of dots or another repeated pattern.

Send a page (`pip install openai`):

```python
import base64
from openai import OpenAI

TASK_PROMPT = "</s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>"

with open("page.jpg", "rb") as f:
    image_b64 = base64.b64encode(f.read()).decode()

client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")
response = client.chat.completions.create(
    model="nemotron-parse",
    messages=[{"role": "user", "content": [
        {"type": "text", "text": TASK_PROMPT},
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + image_b64}},
    ]}],
    temperature=0,
    max_tokens=4000,
    extra_body={"top_k": 1, "repetition_penalty": 1.0, "skip_special_tokens": False},
)
raw_output = response.choices[0].message.content
```

A page that ends with `finish_reason == "length"` is incomplete and should be read again or set aside. On our 200 test pages none does; the longest answer is 1,182 tokens.

**Why the processor (changed 11 Dec 2026).** Until then this card used vLLM's built-in `repetition_detection` (4 to 120 tokens, six times) with `repetition_penalty` 1.1. On lists and inventories with dot leaders (`. . . . .`) that detector ends the whole answer at the leader, and the rest of the page is lost: 3 of our 200 test pages, and the whole difference between vLLM and Transformers on the same 195 pages.

| vLLM request | CER, 195 test pages | Pages cut short |
|---|---|---|
| Built-in `repetition_detection`, penalty 1.1 (this card before 11 Dec) | 7.10 % | 4 |
| **The processor, penalty 1.0 (above)** | **5.31 %** | **0** |
| The processor with the DFlash2 draft | 5.32 % | 0 |
| Transformers, `no_repeat_ngram_size=10` | 5.23 % | 0 |

The processor is one GPU kernel a step (about 0.02 ms) and costs no measurable speed (see Speed). It is written for vLLM's Model Runner V2 and tested on `0.33.0rc1.dev234` and on vLLM main `0.35.0rc1.dev833` (12 Dec 2026). A request can set its own length with `"vllm_xargs": {"no_repeat_ngram_size": N}` (0 turns it off). Without the processor, keep the built-in detector in the request (`"repetition_detection": {"min_pattern_size": 4, "max_pattern_size": 120, "min_count": 6}`), or a looping page runs to the token limit.

### vLLM with the DFlash2 draft

The draft model in `dflash2/` proposes 16 tokens at a time and the reader verifies them in one pass, which makes decoding faster. Add one flag to the command above. The draft is passed as a **local folder**, not as a Hub name:

```bash
PYTHONPATH=./reader/logitsprocs NO_REPEAT_NGRAM=10 vllm serve ./reader \
  --served-model-name nemotron-parse \
  --trust-remote-code \
  --mm-processor-cache-gb 0 \
  --logits-processors no_repeat_ngram:NoRepeatNGram \
  --speculative-config '{"method":"dflash","model":"./reader/dflash2","num_speculative_tokens":16}'
```

Requests stay the same. See [`dflash2/README.md`](dflash2/README.md) for what was measured.

### ONNX Runtime

The same model as three ONNX graphs in float16, for onnxruntime without PyTorch in the decoding loop:

```bash
hf download Gabriel/diffu-nemotron-parse-htr --local-dir ./reader
python reader/onnx/run_onnx.py --model ./reader --onnx ./reader/onnx/fp16 --image page.jpg --published
```

See [`onnx/README.md`](onnx/README.md) for the graphs' inputs and outputs. It has not been run in a browser yet.

## Output format

The answer is a sequence of blocks in reading order:

```
<x_0.1846><y_0.1008>195<x_0.2568><y_0.1367><class_Text>

<x_0.3379><y_0.0539>År 1763 den 15. Martii
så wäl angående rågån¬
gen emellan Litsby och Hag¬
by byars skogar, som be¬
...
```

Each block is: top-left corner, the text (lines separated by newlines), bottom-right corner, class. Here the first block is a page number and the second the start of the body text. Coordinates are fractions of the page width and height.

NVIDIA's helper, included in this repository, turns it into a list of blocks (`pip install beautifulsoup4`):

```python
import sys
sys.path.insert(0, "./reader")  # the downloaded repository
from nemotron_parse import postprocess_document

document = postprocess_document(raw_output, image_size=image.size)
for block in document["blocks"]:
    print(block["class"], block["bbox"], block["text"])
```

## Results

Character error rate (CER), all edits divided by all characters, on the text as transcribed (case, accents and punctuation count). Decoded with Transformers as in the quick start.

| Pages | Before the RL stage | This model |
|---|---|---|
| **Dev**: 974 pages from 5 volumes never used in training | 4.76 % | **4.55 %** |
| **Test**: 195 pages | 5.49 % | **5.23 %** |

Both gains are outside the noise (95 % intervals: +0.10 to +0.33 points on dev, +0.13 to +0.42 on test).

### Against Riksarkivet's current pipeline

The same 195 test pages, scored the same way, read by the line pipeline in use today: YOLO finds regions and lines, then a TrOCR model reads each line ([htrflow](https://github.com/AI-Riksarkivet/htrflow) 0.2.6, greedy, lines top-down).

| Pages | YOLO + TrOCR (2024, `trocr-base-handwritten-hist-swe-2`) | YOLO + Swedish Lion TrOCR (2026) | This model |
|---|---|---|---|
| Test, 195 pages | 15.42 % | 13.28 % | **5.23 %** |
| Running text, 180 pages | 11.22 % | 9.13 % | **3.90 %** |
| Lists, 15 pages | 63.64 % | 60.92 % | **20.55 %** |

Against the Swedish Lion pipeline this model has fewer errors on 150 pages, more on 38, the same on 7. The gain is 8.05 points (95 % interval 5.55 to 10.96). The median page error falls from 4.31 % to 2.70 %. The dev volumes were not read by the pipeline.

Whole-page CER counts every kind of error. Here are the 195 test pages split by kind, as a share of the transcription's characters:

| | Total | Missed | Wrong | Extra | Errors on the text it did read |
|---|---|---|---|---|---|
| YOLO + Swedish Lion TrOCR | 13.28 % | 7.92 % | 2.39 % | 2.98 % | 5.82 % |
| This model | **5.23 %** | **1.74 %** | **2.21 %** | **1.28 %** | **3.55 %** |

- Most of the pipeline's errors (7.9 of 13.3 points) are text it never outputs, mostly lines its detector misses in lists and margins.
- On the text it does read it is also worse: 5.8 % errors against 3.6 %.
- Its characters are misread about as often as this model's (2.4 against 2.2 %).
- Text read in an order other than the transcription's counts once as missed and once as extra, for both. For the pipeline, three different reading orders give the same score, so order is not its main problem.

### Speed

The 200 test pages on one NVIDIA RTX PRO 6000 (Blackwell, 96 GB) with nothing else on the card. The reader runs in vLLM (`0.33.0rc1.dev234`, bfloat16, greedy) from a fresh download of this repository, with the quick start's command and request (the logits processor, the image cache off), on a fresh server for each row, measured on the evening of 11 Dec 2026 with the preprocessing of that day (see below). The old pipeline runs as htrflow does, with its batch sizes (YOLO 8 and 16, TrOCR 32), timed after its models are loaded (8 Dec 2026, same card).

| | Pages in flight | Pages a second | Median seconds a page |
|---|---|---|---|
| YOLO + Swedish Lion TrOCR (htrflow 0.2.6) | 25 a batch | 0.64 | 1.56 (batch time / pages) |
| This model | 1 | 1.16 | 0.81 |
| This model + DFlash2 draft (16 tokens) | 1 | **3.36** | **0.28** |
| This model | 8 | 4.27 | 1.77 |
| This model + DFlash2 draft (16 tokens) | 8 | **6.53** | 1.14 |
| This model | 64 | 6.02 | 10.1 |
| This model + DFlash2 draft (16 tokens) | 64 | **6.93** | 9.0 |
| The same, with our serving patches (see below) | 64 | 7.30 | 8.6 |

- The draft makes one page at a time 2.9 times faster. Under load the gain shrinks to 1.15 times, because the image stage, not decoding, then sets the pace.
- From 64 pages in flight on, the reader is saturated: 128 in flight gave the same throughput (9 Dec).
- The draft accepts on average 8.2 of its 16 proposed tokens at each step. See [`dflash2/README.md`](dflash2/README.md) for 8 and 32 tokens and for its versions.
- It does not change accuracy: in these runs CER on the 195 scored pages is 5.23 to 5.33 % without the draft and 5.25 to 5.31 % with it (Transformers: 5.23 %). The small spread comes from batching: reading 8 pages at a time instead of 1 changes some greedy answers slightly.
- The logits processor costs no speed: one page at a time 527 tokens a second with it, 520 with vLLM's built-in detector (which cut three pages short).
- At every load this model reads pages faster than the old pipeline: from 1.8 times one page at a time to 10 times under load.
- **Faster preprocessing (11 Dec 2026).** `hf_nemotron_parse_processor.py` now scales and cuts the page into patches through a lookup table: the same numbers bit for bit, 26 ms a page in place of 57 on one CPU thread. A download from before that day reads about 0.2 pages a second slower one page at a time.
- **Under load the GPU sets the pace.** On this card the image encoder takes most of the GPU's time, and the card runs at its 300 W limit. Two changes inside vLLM gave us 5 to 6 % more under load at the same CER (6.85 pages a second at 8 in flight, 7.30 at 64): the encoder compiled with `torch.compile`, and FlashAttention 4 in the encoder in place of FlashAttention 2. Both are for this card type (compute capability 12.0, where vLLM does not choose FlashAttention 4 by itself) and are not part of this download: see "Serving it faster" below.

#### Serving it faster

What we run for batch reading is written out in the project's repository: [docs/SERVING.md](https://github.com/Borg93/diffu2/blob/main/docs/SERVING.md) (the environment, one launcher, a small vLLM plug-in, the clients, and how each setting was checked). Measured on the same card on 11 and 12 Dec 2026, draft of 16 tokens, a fresh server for each row:

| Setting | 200 test pages, 64 in flight | 2,000 unseen pages, 128 in flight |
|---|---|---|
| Quick start above | 6.93 pages a second | |
| vLLM main of 11 Dec 2026 (`0.35.0rc1.dev833`), encoder compiled, FlashAttention 4 in the encoder | 7.33 | 9.35 |
| + FP8 attention in the encoder | 8.25 | 10.34 |
| **+ FP8 weights in the encoder's MLP layers (what we run)** | **8.98** | **11.35** |
| + FP8 weights in all the encoder's linear layers | 9.43 | 12.08 |

- The bold row reads running text as the quick start does: CER 5.32 % on the test pages, and on 954 dev pages without tables as many pages read better as worse than without FP8 (3.98 to 4.00 % in four servers against 4.00 to 4.13 % in four without FP8).
- `fp8_encoder_scales.json` in this repository holds the scales FP8 attention needs for this checkpoint (calibrated on 2,000 unseen pages). FP8 attention on this card type also needs the plug-in from the project's repository: vLLM does not start it on compute capability 12.0 by itself.
- FP8 weights on every linear layer are a little faster still and cost a little: 4.03 to 4.16 % on the same pages in four servers, each above every run of the bold row. Pages with tables are read less steadily by every FP8 row (a few of our 20 dev pages with tables move between two readings); we have too few to say more.
- Under load the image encoder takes about 80 % of the GPU's time, which is why these settings help and the draft's length (8, 16 or 32 tokens) does not: all three read 9.2 to 9.3 pages a second at 128 in flight without FP8.
- Feeding the server from Ray Data costs nothing when one actor keeps all the server's slots full, and a second card with its own server and actor doubles the rate (22.5 against 11.3 pages a second).
- vLLM's own benchmark (`vllm bench serve`) agrees: 8.8 pages a second against 7.2 without FP8 at 64 in flight.

<details>
<summary>More numbers, and how to read them</summary>

| Pages | Decoding | Before the RL stage | This model |
|---|---|---|---|
| Test, all 197 pages | Transformers | 6.66 % | 6.53 % |
| Test, 195 pages | vLLM | 7.26 % | 7.11 % |
| Test, all 197 pages | vLLM | 8.42 % | 8.40 % |

- Two of the 197 test pages have a ground truth that covers only part of the page, which costs every model about 1,250 edits on each. The 195-page rows leave them out.
- The test pages come from volumes that also contributed training pages. The dev pages come from volumes held out entirely, so dev is the better estimate for unseen material.
- With vLLM's built-in repetition detector, vLLM scored worse than Transformers on a few long list pages (7.10 against 5.23 %): the detector cut them short. With the logits processor of the quick start vLLM reads 5.31 %. The difference was in the decoding settings, not in the weights.
- Not reported here: word error rate.

</details>

## Training

Starting point: `nvidia/Nemotron-3.5-Parse` at revision `72ad4d71`. Every training image is a single page.

| Stage | Data | Test CER after it |
|---|---|---|
| 1. Pretraining on machine-labelled pages | 138,191 archive pages, labelled by an earlier version of this model | |
| 2. Fine-tuning on ground truth | 49,491 pages of Riksarkivet's GT-Lejonet HTR ground truth (February 2026), 2 epochs | 6.66 % |
| 3. Reinforcement learning (GRPO) | 2,048 ground-truth pages, 1,024 updates, decoder only | **6.53 %** |

For comparison, on an earlier cut of the same test pages, fine-tuning without stage 1 scored 7.55 % where stages 1 and 2 scored 6.63 %.

The reinforcement-learning stage rewards the complete answer for a page: 80 % character accuracy and 20 % box agreement, set to zero if the answer loops or does not finish. Settings: 16 pages per update with 4 sampled answers each, temperature 1.0, learning rate 1e-6, KL penalty 0.1 towards the stage 2 model.

## Limitations

- **Lists and tables are the weakest pages** (20.6 % CER on the 15 list pages of the test set). The model was not trained to output a table as a table.
- **Long, repetitive pages can loop** when nothing guards against it (2 of the 197 test pages under plain greedy decoding). Use the quick start's settings (Transformers: `no_repeat_ngram_size=10`; vLLM: the logits processor) and check `finish_reason`.
- **Trained on handwritten Swedish archive records.** Other languages, scripts and printed material are untested.
- **One page per image.** A two-page opening must be cut at the fold before reading.
- **NVIDIA's one-token MTP speed-up is not supported.** Its extra prediction head was not trained with these weights, so NVIDIA's MTP serving route does not apply. Use the DFlash2 draft instead.

## Repository contents

| Path | What |
|---|---|
| `model.safetensors`, configs, tokenizer | the fine-tuned reader |
| `dflash2/` | the draft model for speculative decoding in vLLM |
| `onnx/` | the reader as ONNX (float16) with a Python runner |
| `logitsprocs/no_repeat_ngram.py` | the vLLM logits processor of the quick start: no 10 output tokens twice |
| `fp8_encoder_scales.json` | scales for FP8 attention in the encoder (see "Serving it faster") |
| `runs/` | training curves of the three stages (pretrain, fine-tune, RL) as TensorBoard files; see the Training metrics tab |
| `hf_*.py`, `nemotron_parse/`, `postprocessing.py` | NVIDIA's model and postprocessing code, unchanged |

NVIDIA's benchmark results and its sub-cards on bias, privacy and safety describe the base weights and are not copied here; see the [base model](https://huggingface.co/nvidia/Nemotron-3.5-Parse).

## License

[OpenMDW License 1.1](LICENSE), the same as the base model. `LICENSE`, `THIRD_PARTY_NOTICES.md` and `TOKENIZER_ATTRIBUTION.md` are NVIDIA's and are included unchanged. What changed: the weights of the reader and of the draft.
