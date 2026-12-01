# Drawing synthetic archive pages on a KubeRay cluster

This guide is for running the page generator on a Ray cluster on Kubernetes (KubeRay) with several Blackwell GPUs per
node. It assumes no knowledge of this repository. Every value that depends on your site is written as `<placeholder>`;
replace them all (`grep -n '<' deploy/kuberay/*.yaml` lists the ones in the manifests). How Ray Data runs, retries
and fails the stages, and why the code is built the way it is, is in [RAY.md](RAY.md).

## 1. What it does

A run turns a file of page jobs into synthetic archive pages: each job names a real page layout (a PAGE XML file, the
template) or gives one inline, the text to write into its lines (or none: its lines keep their own), the style (archive,
years, paper, ink) and a sample page whose paper, kind of scan and pen to take. A fine-tuned MOSS-Image model draws
the page whole; a handwriting reader (TrOCR) reads every line back; the page's exact ALTO and PAGE XML labels are
written from the plan, with every line the reader could not confirm tagged `unclear`. Ray Data does the scheduling: it reads the run
file, plans pages on CPU workers, and hands them to a pool of GPU actors, each holding one copy of the model, the same
batch pattern as Ray Data LLM's batch inference (a dataset of rows, a `map_batches` stage of a callable class with
`concurrency` actors, then a sink). The driver commits the drawn pages to a Lance table as they arrive, so a stopped run
resumes where it stopped.

```
run.jsonl  one page job per line (template or layout, text, style, sample page, seed, id)
   |
   |  ray.data.read_text(run.jsonl)        Ray Data reads the run file, a line a row
   v
   flat_map(plan_rows)                     CPU tasks: write the text, if any, into the page and plan it whole;
   |                                       an opening becomes its two pages; pages already in the table are skipped
   v
   map_batches(DrawActor,                  GPU actor pool, one MOSS-Image pipeline and one TrOCR judge per actor:
               concurrency=GPUs x A,       draw the page from its sample, read every line back, write ALTO and PAGE
               num_gpus=1/A)               (A = --actors-per-gpu)
   |
   v
   lance_ray.write_lance(stream=True)      the driver commits every --commit-every pages
   |
   v
<out>/pages.lance        one row per page: the JPEG (Blob v2), ALTO, PAGE, text, per-line reads, seed, provenance
<out>/runs/<run>.json    each run's settings, counts and timing
```

The code is `packages/runner` (`diffu-run`, `diffu-run-export`); the drawing itself is the page pipeline
(`packages/page`) around our own MOSS-Image implementation (`packages/moss`).

## 2. Prerequisites

- A Kubernetes namespace you can create Jobs, RayJobs, PersistentVolumeClaims and Secrets in, and `kubectl`.
- The KubeRay operator, 1.6 or newer (the manifests here were checked against the 1.7.1 CRDs).
- GPU nodes with the NVIDIA device plugin (`nvidia.com/gpu` resources) and an NVIDIA driver for CUDA 13 (580 or
  newer): the image's PyTorch is built for CUDA 13.0 and brings its own CUDA libraries.
- Storage: one volume for the models (about 45 GB, read by every pod), one for the inputs (templates, sample images,
  run files, settings; read by every pod) and one for the outputs (written by the head pod only). Every pod must mount
  the models and inputs at the same paths: a model directory and a run file name their files by absolute path.
- A container registry the cluster pulls from, and a machine with `docker buildx` to build the image.
- Network access to huggingface.co once, while staging the models (section 3). The run itself never downloads.

## 3. The model artifacts

| Artifact | What it is | Version | Size | Staged at (example) |
|---|---|---|---|---|
| MOSS-Image-Base, `text_encoder/` `tokenizer/` `vae/` | the frozen Qwen3.5-9B text encoder, its tokenizer and the VAE (`AutoencoderKLFlux2`) that every MOSS-Image model shares | `OpenMOSS-Team/MOSS-Image-Base` at revision `85975793d8b3d432f1b6e27f352abaa4c2a4c0d3` | 16.8 GB + 0.02 GB + 0.25 GB | `/models/MOSS-Image-Base` |
| The fine-tuned DiT | our MOSS-Image transformer trained at 2 MP to draw from a sample page placed above the page (the sample-above model): `config.json` (it says `reference_place: above`), `diffusion_pytorch_model.safetensors` (5.1 B parameters, bf16) and `export.json` (it says the DiT takes a sample image) | [`Gabriel/diffu-moss-above`](https://huggingface.co/Gabriel/diffu-moss-above) at commit `3d5d3d966a0d32d4b9573c3d6a6d2324d19bb5a8`, or a checkpoint folder you are handed | 10.2 GB | `/models/dit/diffu-moss-above` |
| The handwriting judge | the Swedish TrOCR model every drawn line is read back with | `Riksarkivet/trocr-base-handwritten-hist-swe-2` at revision `aa79fcb1850bf3155ebc442570d6c6bfc0ac8100` | 1.5 GB | `/models/trocr-base-handwritten-hist-swe-2` |
| The model directory | a 2 KB `modular_model_index.json` naming where the text encoder, tokenizer, VAE and DiT are (written by `diffu-moss-init`) | written on the cluster | - | `/models/moss-<dit-name>` |
| A hand's adapter (optional) | a PEFT LoRA adapter of Base's own DiT, one collection's handwriting ("A hand's adapter", below) | `Gabriel/diffu-moss-hand-<hand>`, four, public | 0.16 GB | `/models/adapters/<hand>` |

Only safetensors are loaded, no remote code runs (`trust_remote_code` is never set), and the image sets
`HF_HUB_OFFLINE=1`: a run reads the staged files and nothing else. The Base snapshot's own `transformer/` is not needed
when you draw with a fine-tuned DiT.

### Staging them on the cluster

Pick one way to get the files onto the models volume.

**A. A PersistentVolumeClaim filled by a staging Job (recommended).** `deploy/kuberay/volumes.yaml` creates the three
claims (models, data, outputs); `deploy/kuberay/stage-models.yaml` runs a Job in the inference image that downloads
the Base folders and the judge at their pinned revisions, fetches the DiT (`DIT_REPO`, `DIT_REVISION`, `DIT_NAME`:
see C), and writes the model directory. Fill in their placeholders, then:

```bash
kubectl -n <namespace> apply -f deploy/kuberay/volumes.yaml
kubectl -n <namespace> create secret generic diffu-hf-token --from-literal=token=<a read token>  # a private DiT only
kubectl -n <namespace> apply -f deploy/kuberay/stage-models.yaml
kubectl -n <namespace> logs -f job/diffu-stage-models
```

The data volume (`diffu-data`, mounted at `/data`) is yours to fill: the templates, the sample images, the run files
and `draw.json`, copied in with your site's tool (`kubectl cp` into a pod that mounts it, rsync, object storage).

**B. Object storage.** Copy the same folder layout into the volume with your site's tool, for example from a pod that
mounts the claim (`aws s3 sync s3://<bucket>/models/ /models/`, `rclone copy <remote>:models /models`), then write the
model directory as in "The model directory" below.

**C. A model repository.** The DiT to draw with is `Gabriel/diffu-moss-above` at commit
`3d5d3d966a0d32d4b9573c3d6a6d2324d19bb5a8`: set the staging Job's `DIT_REPO` and `DIT_REVISION` to them and
`DIT_NAME` to `diffu-moss-above`, as the committed manifest does, so the model directory is
`/models/moss-diffu-moss-above` (the Secret's read token is needed only for a repository that is not public). A DiT of your own is uploaded once by the person who trained it:

```bash
hf upload <org>/<dit-repo> <path to the checkpoint>/transformer . --private
```

and the staging Job, given its `DIT_REPO`, `DIT_REVISION` and `DIT_NAME`, downloads it with a read token from a Secret
(`hf download <org>/<dit-repo> --revision <commit> --local-dir /models/dit/<dit-name>`). Pin the commit, as the Base
and the judge are pinned.

Whichever way: the files must be readable by the image's user (UID 10001). A checkpoint copied with its permissions
kept can arrive as `-rw-------`; make it readable (`chmod -R a+rX /models`).

### The model directory

`diffu-moss-init` writes a small model directory naming the Base folders and the DiT by **absolute path**, so write it
on the cluster, with the volume mounted where the RayJob mounts it (`/models`); a directory written elsewhere is
refused at the start of a run ("names component folders that are not on this machine"). The staging Job does this;
by hand, in any pod of the image that mounts the volume read-write:

```bash
diffu-moss-init --base /models/MOSS-Image-Base --transformer /models/dit/<dit-name> --out /models/moss-<dit-name>
```

It prints whether the model takes a sample image (`takes a reference image`): a DiT trained with sample pages does,
and only such a DiT may be given pages with a `reference` (section 5).

### A hand's adapter (optional)

A hand LoRA draws in one collection's handwriting from the caption alone, no sample page: a PEFT LoRA adapter of
MOSS-Image-Base's own DiT (156 MB), loaded onto the DiT as each actor loads the pipeline. Four are published, public:
`Gabriel/diffu-moss-hand-pahlman`, `Gabriel/diffu-moss-hand-landskapshandlingar`,
`Gabriel/diffu-moss-hand-overstathallarambetet-1715` and `Gabriel/diffu-moss-hand-eight` ([MOSS.md](MOSS.md), "Hand
LoRAs"). A hand needs Base's `transformer/` staged too, and a model directory of Base's own DiT; stage both as the rest
is staged (in a pod with network access, the volume mounted read-write):

```bash
hf download OpenMOSS-Team/MOSS-Image-Base --revision 85975793d8b3d432f1b6e27f352abaa4c2a4c0d3 \
  --include "transformer/*" --local-dir /models/MOSS-Image-Base
hf download Gabriel/diffu-moss-hand-pahlman --local-dir /models/adapters/pahlman
diffu-moss-init --base /models/MOSS-Image-Base --out /models/moss-base
```

The run then names the model directory and the adapter, `--model /models/moss-base --lora hand=/models/adapters/pahlman`
(section 7), and every page of it is drawn with that hand: one hand a run, and one `--out` holds the pages of one
model, adapter and settings. Its pages give no `reference` (Base takes none), and their `style` names the collection
as the hand was trained on it (the adapter's model card). In `draw.json`, `"fuse_loras": true` merges the adapter into
the DiT's weights at load, so a step runs no LoRA matmuls; MXFP8, a package and `compile_blocks` (section 12) take an
adapter only fused.

## 4. Building the image

`.docker/inference.dockerfile` builds one image for the head and the GPU workers: Ubuntu 24.04, a uv-managed Python
3.13, and the workspace installed from `uv.lock` (PyTorch 2.14 for CUDA 13.0, Ray 2.59, diffusers at the commit the
lock pins, Lance) as wheels, running as UID 10001, with no weights in it. From the repository root:

```bash
docker buildx build -f .docker/inference.dockerfile --platform linux/amd64 \
  --build-arg BUILD_DATE=$(date -u +%FT%TZ) --build-arg VCS_REF=$(git rev-parse HEAD) \
  --build-arg VERSION=$(git describe --always) \
  -t <registry>/diffu-inference:<tag> --push .
```

Use `--platform linux/arm64` for Grace (GB200) nodes. The build needs network access (it downloads the locked wheels)
and about 15 GB of disk. The image is about 7 GB (6.8 GB built for arm64), nearly all of it PyTorch and the CUDA
libraries.

To try it on one machine with a GPU: `docker run --rm --gpus all <registry>/diffu-inference:<tag> diffu-run --help`.

## 5. Writing a run file

A run file has one page job per line (JSON Lines), the input of `diffu_page.draw.jobs.PageJob`:

| Field | Required | Meaning |
|---|---|---|
| `id` | yes | the page's name: unique in the run file and across everything written into one `--out`. It names the image (`<id>.jpg` in the labels), seeds the noise, and is what a resumed run skips by. A plain file name (no `/`). |
| `template` | one of `template` and `layout` | a PAGE or ALTO file whose layout to draw (its lines, regions and ruled lines are kept) |
| `layout` | one of `template` and `layout` | the page's layout inline: `{"width": ..., "height": ..., "lines": [...]}` in pixels. A line needs only its `box`, `[x0, y0, x1, y1]`; it may also give `text`, `kind` (default `body`, running text; or `heading`, `marginalia`, `page-number`, ...), `production` (`printed` or `handwritten`; default: drawn as handwriting), `baseline_y` (default the box's bottom) and `block` (lines of one block are read together, top to bottom; default one block). Optional `rules`, its ruled lines: `{"x0": ..., "y0": ..., "x1": ..., "y1": ...}`. A layout is one page: it takes no `side` and is never split. |
| `text` | no | the text to write into the running-text (`body`) lines, in order (a form's printed lines among its handwriting keep theirs); a blank line ends a paragraph. Lines beyond the end of the text are left out; other lines keep their own text. Without it every line keeps its own text, so each line of a `layout` must then hold one. |
| `style` | yes | `{"provenance": {"title": ..., "years": ...}, "look": {"greyscale": ..., "paper": ..., "ink": ...}}`: paper is one of grey, light grey, white, off-white, cream, yellowed; ink one of black, dark grey, faded grey, dark brown, brown, faded brown |
| `reference` | for a model that takes a sample image | `{"image": <a sample page>, "caption": "sample"}`. `caption` must be a form the DiT was trained on; the sample-above model's is `sample`. |
| `side` | no | `left` or `right` to draw one page of a template's two-page opening; without it an opening is drawn as both its pages, as `<id>_left` and `<id>_right` |
| `page_pixels` | no | the page's size in pixels (default: the run's `--page-megapixels`, which is 2.0 MP, the model's training size, unless the run names another). The sample-above model is trained at 2 MP: give `2000000` here, or run with `--page-megapixels 2`. |
| `seed` | no | added to the id's own seed (default 0) |

The layout and the text are two separate choices. Text written into a template, or into a layout whose lines hold text,
takes as many characters a line as the page's own lines do (their median characters per pixel of line width, over the
lines of 10 characters or more). Text written into lines with no text to measure, a layout of boxes alone, takes about
3.7 characters per unit of a line's width over its height (`CHARS_PER_LINE_ASPECT`, the median over 24,807 handwritten
GT lines; half of them hold 2.8 to 4.8), so a 1600 x 80 px box takes about 74.

A worked example, `/data/runs/example.jsonl`, one line of each combination (the first draws the right page of an
opening; the second, with no side, both pages if its template is an opening, as `pahlman-0001_left` and
`pahlman-0001_right`):

```json
{"id": "jamtland-0001", "template": "/data/templates/jamtland/0105.xml", "side": "right", "text": "Anno 1649 den 6 Aprilis Tå laga tingh höltz medh Allmogen uthi Räfsundh ...", "style": {"provenance": {"title": "the court records of Jämtlands domsaga", "years": "1649"}, "look": {"greyscale": false, "paper": "cream", "ink": "black"}}, "reference": {"image": "/data/samples/jamtland/sample-01.jpg", "caption": "sample"}}
{"id": "pahlman-0001", "template": "/data/templates/pahlman/0015.xml", "style": {"provenance": {"title": "Carl Fredrik Påhlman's travel journals", "years": "1826"}, "look": {"greyscale": false, "paper": "off-white", "ink": "dark grey"}}, "reference": {"image": "/data/samples/pahlman/sample-03.jpg", "caption": "sample"}, "seed": 7}
{"id": "boxes-0001", "layout": {"width": 1400, "height": 2000, "lines": [{"box": [150, 200, 1250, 270], "kind": "heading", "text": "Anno 1650"}, {"box": [150, 320, 1250, 390]}, {"box": [150, 410, 1250, 480]}, {"box": [150, 500, 1250, 570]}]}, "text": "Tå laga tingh höltz medh Allmogen uthi Räfsundh ...", "style": {"provenance": {"title": "the court records of Jämtlands domsaga", "years": "1650"}, "look": {"greyscale": false, "paper": "cream", "ink": "black"}}, "reference": {"image": "/data/samples/jamtland/sample-01.jpg", "caption": "sample"}}
{"id": "boxes-0002", "layout": {"width": 1400, "height": 2000, "lines": [{"box": [150, 200, 1250, 270], "text": "Anno 1650 den 3 Maij"}, {"box": [150, 290, 1250, 360], "text": "kom för Rätten Olof Jonsson"}]}, "style": {"provenance": {"title": "the court records of Jämtlands domsaga", "years": "1650"}, "look": {"greyscale": false, "paper": "cream", "ink": "black"}}, "reference": {"image": "/data/samples/jamtland/sample-01.jpg", "caption": "sample"}}
```

They are, in order: a template with new text; a template keeping its own text; a layout of boxes with new text (its
heading keeps its own); a layout keeping its lines' own text.

A run file is usually written by a script from a list of templates or layouts, texts and samples; build each line
with `PageJob(...).model_dump_json()` and it is valid by construction. Name every template and sample by its absolute
path on the volumes (pages are planned and drawn on other nodes, in working directories of their own). A run is
refused before any model loads if a line is not a page job (both or neither of `template` and `layout`; a layout with
a `side`, no lines, a box off its page or a line left without text), an id is missing or repeated, a template or
sample image is named by a relative path or is not on the volume, or a sample is given to a model that takes none.
Keep run files to tens of thousands of lines: the head reads the whole file once to check it.

## 6. Draw settings

The draw settings are one JSON object, `--draw-settings /data/runs/draw.json`, of
`diffu_page.draw.pipeline.DrawSettings` fields; a field it leaves out keeps its default, and without the option every
default holds. For example:

```json
{"steps": 28, "guidance_scale": 2.0, "guidance_stop": 1.0, "device": "cuda"}
```

Guidance 2 rather than the default 3: on six held-out pages the ink's
colour was 11.0 (Delta E) from the sample's at 3 and 5.2 at 2, the strokes 1.23 and 1.13 times the sample's width, the
words the same ([MOSS.md](MOSS.md), "Guidance"). Guidance on every step (`guidance_stop` 1) rather than
the field's default, the first half: on 40 held-out pages read back line by line (1 Dec 2026, section 13), stopping
after half the steps left 7.5 % of the characters read wrong against 5.5 %, for a quarter less time; stopping after
three quarters showed no loss.

| Field | Default | Meaning |
|---|---|---|
| `steps` | 50 | denoising steps per page: the main speed and quality knob |
| `guidance_scale` | 2 | how hard guidance pushes toward the caption (`null`: MOSS-Image's own 3, whose ink is too dark against sample pages) |
| `reference_guidance_scale` | 1 | above 1 also pushes toward the sample page (a third pass a step, so slower; it did not move the hand) |
| `engine` | `ours` | what draws a page: `ours`, this pipeline in each actor; `sglang`, an SGLang Diffusion server the run is given by `--sglang-url` (section 13), which takes the steps and the guidance scale and no other setting of this table |
| `guidance_stop` | 0.5 | the share of the steps after which guidance stops: one pass a step after it. Set 1: the default's half is a quarter faster and read back 2 points worse on 40 pages; 0.75 showed no loss (section 13) |
| `sampling_shift` | MOSS-Image's own, 5 | the timestep shift |
| `max_line_cer` | 0.25 | a line the judge reads with a higher character error rate is tagged `unclear` in the labels |
| `lora_scale` | 1 | how strongly a hand's adapter (`--lora`, section 3) applies: 1 as trained, 0 not at all |
| `fuse_loras` | false | merge the adapter into the DiT's weights at load: no LoRA matmuls a step, but it can no longer be switched |
| `sampler`, `cache`, `compile_blocks`, `precision`, `text_encoder_precision`, `aoti_package` | off | the speed options of section 12 |
| `device` | `cuda` | `cpu` only for tests (with `--gpus 0`) |

The settings reach every actor whole: a field the page pipeline gains (such as the precision options of section 12)
works in a run without a change to the runner. A key that is not a field is refused, so a typo cannot silently fall
back to a default. `repair_passes` is refused: a run draws each page once (redrawing rejected lines is to become its own
stage). One `--out` holds pages of one model and one set of draw settings: a run into an `--out` drawn otherwise is
refused.

## 7. Submitting a run

`deploy/kuberay/rayjob.yaml` is a RayJob: KubeRay starts a Ray cluster (a CPU head and a group of GPU workers), runs
`diffu-run` on the head once the cluster is up, and deletes the cluster when the run ends. Fill in its placeholders
(image, claims, node selector, replicas, the run file), then:

```bash
kubectl -n <namespace> apply -f deploy/kuberay/rayjob.yaml
kubectl -n <namespace> get rayjob diffu-pages -w                 # JOB STATUS: RUNNING, then SUCCEEDED
kubectl -n <namespace> logs -f job/diffu-pages                   # the submitter: the run's own output
kubectl -n <namespace> port-forward svc/<head service> 8265:8265  # the Ray dashboard (kubectl get svc lists it)
```

The run's entry point, as the RayJob gives it:

```bash
diffu-run --jobs /data/runs/example.jsonl --draw-settings /data/runs/draw.json \
  --model /models/moss-<dit-name> --out /outputs/<run-name> --page-megapixels 2 \
  --htr-model /models/trocr-base-handwritten-hist-swe-2 --htr-revision "" \
  --gpus <total GPUs> --actors-per-gpu 1
```

It ends with one line, for example `run 20261101T120000123456Z: 1998 pages drawn, 2 failed, 0 already drawn before
it; 1210 pages an hour over 99.1 min, 23.4 s a page on an actor (median)` (the numbers here are made up).

A run in a hand's handwriting (section 3, "A hand's adapter") names Base's model directory and the hand's adapter:

```bash
diffu-run --jobs /data/runs/pahlman.jsonl --draw-settings /data/runs/draw.json \
  --model /models/moss-base --lora hand=/models/adapters/pahlman --out /outputs/pahlman \
  --htr-model /models/trocr-base-handwritten-hist-swe-2 --htr-revision "" --gpus <total GPUs>
```

A run drawn by an SGLang Diffusion server, the route to use on Blackwell cards (section 13: the server is started
first, the draw settings say `"engine": "sglang"`, and the run's actors send it their pages):

```bash
diffu-run --jobs /data/runs/example.jsonl --draw-settings /data/runs/draw.json \
  --model /models/moss-<dit-name> --out /outputs/<run-name> --page-megapixels 2 \
  --htr-model /models/trocr-base-handwritten-hist-swe-2 --htr-revision "" \
  --gpus 1 --actors-per-gpu <pages the servers draw at once> --sglang-url http://<server or head>:30000
```

## 8. Scaling knobs

| Knob | Where | What it does |
|---|---|---|
| GPU worker pods | `workerGroupSpecs[].replicas` | nodes (or node slices) of GPUs |
| GPUs per pod | `nvidia.com/gpu` in the worker's resources | KubeRay gives Ray as many GPUs |
| `--gpus` | entry point | GPUs the run draws on (default: every GPU the cluster has when it starts); set it to replicas x GPUs per pod |
| `--actors-per-gpu` | entry point | pipelines sharing a GPU, each a whole copy of the model (about 35 GB: the DiT 10 GB, the text encoder 17 GB, the VAE, the judge and the activations; to be measured). 1 by default; 2 may fit a 96 GB card, and helps only if one actor leaves the GPU idle (measure, section 11) |
| `--cpus-per-actor` | entry point | CPUs Ray keeps for each actor (default 1); pages are planned on the rest, so leave some |
| `--commit-every` | entry point | drawn pages per commit to the table (default 64): what a crash can lose, and how many small files the table gets |
| `--page-megapixels` | entry point | the size a page is drawn at, unless its job gives `page_pixels` (default 2.0) |
| `steps` | draw settings | time per page is about proportional to it |
| `--attention` | entry point | the attention kernel (section 15) |

Memory per GPU pod: each actor reads about 28 GB of weights through the host's memory while it loads; give a pod at
least 48 GiB per actor plus 16 GiB, and a `/dev/shm` of about 16 GiB for Ray's object store (the manifest does).

## 9. Outputs and how to read them

`<out>/pages.lance` is a Lance table (file format 2.2), one row per page:

| Column | Type | Meaning |
|---|---|---|
| `id` | string | the page's id |
| `image` | Blob v2 | the page as JPEG; null when it failed |
| `width`, `height` | int32 | its size in pixels |
| `alto_xml`, `page_xml` | large string | its labels, ALTO 4 and PAGE 2019; both name the image `<id>.jpg` |
| `text` | large string | its lines' texts in reading order, a line each |
| `lines` | list of {text, read, cer, numbers_differ} | each line's text and what the judge read in its box |
| `unclear_lines` | int32 | lines the labels tag `unclear` |
| `seed` | int64 | the noise seed it was drawn from |
| `template` | string | its template; null for a page given as a layout |
| `job` | large string | the page job as drawn (JSON): it draws the page again |
| `model` | string | the model directory that drew it |
| `run` | string | the run that drew it (`<out>/runs/<run>.json`) |
| `seconds` | float32 | drawing, judging and labelling it on its actor |
| `error` | string | why it failed; null when it was drawn |

As files, to look at or to hand to a tool that reads files (`<id>.jpg`, `<id>.alto.xml`, `<id>.page.xml`):

```bash
diffu-run-export --out /outputs/<run-name> --to /outputs/<run-name>/files --limit 20
diffu-run-export --out /outputs/<run-name> --to /tmp/two --id jamtland-0001 --id pahlman-0001_left
```

In Python (`pip install pylance==13.0.0`, or inside the image):

```python
import lance

pages = lance.dataset("/outputs/<run-name>/pages.lance")
print(pages.count_rows(), "rows;", pages.count_rows(filter="error IS NULL"), "drawn")
failed = pages.to_table(columns=["id", "error"], filter="error IS NOT NULL").to_pylist()
for batch in pages.to_batches(
    columns=["id", "image", "alto_xml"], filter="error IS NULL", batch_size=64, blob_handling="all_binary"
):
    for row in batch.to_pylist():
        jpeg, alto = row["image"], row["alto_xml"]  # bytes and str
```

On a Ray cluster, `lance_ray.read_lance("/outputs/<run-name>/pages.lance", columns=[...])` reads it as a Ray dataset,
for a later pass such as a judge. A long run leaves many small fragments (one per commit): compact the table once it
is done, `lance.dataset(path).optimize.compact_files()`.

## 10. Resuming after a failure

Run the same command again, with the same `--out`. The run reads the ids the table holds drawn and skips them, deletes
the rows of pages that failed and draws those again, and appends; nothing is drawn twice. What happens to the work in
flight when something breaks:

| What broke | What happens |
|---|---|
| a page cannot be planned or drawn (an unreadable template, GPU memory) | the page's row keeps the error and the run goes on; a rerun draws it again |
| an actor's process dies (a crash, a node lost) | Ray restarts it and draws its page again, up to 3 times |
| a CUDA fault (an illegal memory access: the device cannot be trusted) | the actor exits on purpose; Ray restarts it, as above |
| the head pod or the driver dies, or the RayJob is deleted | the pages committed so far stay; at most `--commit-every` pages are lost. Rerun. |

A rerun is refused if `<out>/runs/` shows earlier runs with another model, draw settings, page size or judge. Two runs
must not write into one `--out` at the same time.

## 11. Measuring throughput

**Measured on one RTX PRO 6000 Blackwell (27 Nov to 1 Dec 2026, 40 held-out pages at 2 MP, 28 steps, guidance 2,
each page read back):** an SGLang Diffusion server with SageAttention, guiding every step, draws a page in 60.4-60.7 s
(59 pages an hour a GPU) with no measurable loss against 72.8 s without SageAttention; our own pipeline compiled draws
one in 58.2 s guiding the first half of the steps, which reads back 2 points worse, and in about 75 s guiding every
step. Section 13 has the route and every setting tried. What follows is how throughput was estimated before, and how
to measure it on a cluster.

### What was known before the measurement (26 Nov 2026)

A normal page (2 MP with its sample: about 14,000 tokens a pass) drawn guided at the defaults (Euler 28 steps,
guidance over the first half) is 42 passes of the DiT, which take nearly all of its time.

| Where | Not compiled | Compiled (bf16) | Measured or estimated |
|---|---|---|---|
| ZeroGPU, half an RTX PRO 6000 | 0.16 s a pass and thousand tokens: about 100 s a page | 1.5 times faster a pass: about 70 s a page | the rate measured on fast pages (20-21 Nov); a guided page worked out from it |
| A whole RTX PRO 6000 | not measured | likely 35-50 s a page, 70-100 pages an hour a GPU | a guess until measured below |

Compiling is always worth it (1.5-1.74 times a pass, the same memory and page; section 12). MXFP8 (2.4 times on the
Spark) changes the ink and letters and is not ready; NVFP4 is not implemented (section 12, TODO.md).

### On one workstation with RTX PRO 6000 cards: the quickest real figure

The demo Space runs on any GPU with 48 GB or more, builds its compiled blocks for that GPU at start-up and prints each
page's drawing time, so it gives a cluster card's seconds a page without a cluster. It needs Linux, `uv`, a driver
whose `nvidia-smi` shows CUDA 13.0 or later (else torch from the cu128 index), and a Hugging Face token that reads the
Space (it is private; the model is public).

    nvidia-smi                       # note the card, driver and CUDA version
    hf auth login
    hf download Gabriel/diffu-archive-pages --repo-type space --local-dir pagedemo
    cd pagedemo
    uv venv -p 3.12 && source .venv/bin/activate
    uv pip install -r requirements.txt gradio==6.30.0 spaces

1. **One card, compiled:** `CUDA_VISIBLE_DEVICES=0 python app.py` (the first start downloads about 30 GB, then
   compiles; the log says if that fails). Open `http://127.0.0.1:7860`: the first template and sample, guided, 2 MP,
   28 steps, seed 7. Draw the same page twice and keep the second "drawn in N s" from the status line (the first pays
   for warming up). The same in fast mode. Note the peak memory in `nvidia-smi` while it draws.
2. **One card, not compiled:** the same with `PAGEDEMO_COMPILE=0`.
3. **Every card at once:** one copy a GPU, each on its own port (`CUDA_VISIBLE_DEVICES=1 GRADIO_SERVER_PORT=7861
   python app.py`, and so on), three guided pages drawn on each at the same time. If each is about as fast as one card
   alone, the machine draws the number of cards times as many pages.

Keep a table of mode, compiled or not, one card or all, and seconds a page (pages an hour a GPU is 3600 divided by
it), with the card, driver, CUDA and torch versions, and put it in [MOSS_RUNS.md](MOSS_RUNS.md) and the table above.

### On the cluster

To measure it on your cluster:

1. Draw a short run of real pages, about 8 pages per actor, with the settings you mean to use.
2. Read its summary line, or `<out>/runs/<run>.json`: `drawn`, `started` and `finished` give pages an hour including
   the model load; `median_seconds` is the steady time per page on one actor, so the pool's steady rate is about
   `actors x 3600 / median_seconds` pages an hour.
3. Run it again with `--actors-per-gpu 2` (into a new `--out`) and keep whichever draws more pages an hour, if the
   card's memory holds both (`nvidia-smi` on a worker while it runs).
4. For where the time goes on one GPU, profile with the single-machine command on three pages whose lines give
   `page_pixels` (with `--jobs`, `diffu-generate` draws a page whole only when its line says so): `diffu-generate
   --jobs <run file> --model /models/moss-<dit-name> --out <dir> --profile <trace dir>` records pages 2 and 3 after
   a warm-up page; the trace's kernel names show the attention kernel.

A yardstick: SGLang's MOSS-Image integration reports 0.296 images a second at 1024 x 1024, 20 steps and batches of 4
on one H200 (BF16, eager). Our pages are not that workload: 50 steps by default, the sample page in every pass, and
the judge after each page.

## 12. Faster drawing: what was measured, and the options

Nearly all of a page's time is the DiT's passes (94 % of a fast page on the Spark; the judge's read-back, the VAE and
the text encoder share the rest), and a pass's time follows its tokens, the page's, the sample's and the prompt's
(with the first student on the Spark 0.59-0.66 s a thousand: 4.4 s at 7,500 tokens, a 1 MP page, 9.0 s at 13,900). So
a page gets faster by fewer passes or by cheaper ones. Everything below was measured on the DGX Spark (GB10) on 20-21
Nov 2026 with the sample-above model at 2 MP, each row in [MOSS_RUNS.md](MOSS_RUNS.md), and one on the demo Space's
ZeroGPU (half an RTX PRO 6000 Blackwell); nothing is measured on a cluster's Blackwell cards yet (section 11).

| Change | Gain | The page |
|---|---|---|
| Guidance over the first half of the steps (`guidance_stop: 0.5`, the default since 21 Nov) | 26-27 % less time for a guided page | the same page (ink, lines read back) at guidance 3 and at 2; over the first third a letter lost 4 of 15 lines |
| UniPC in 16 steps instead of Euler in 28 (`sampler: "unipc"`, `steps: 16`) | 44-47 % less time | read back the same; one word garbled and one page's paper mottled |
| A first-block step cache on Euler's 28 (`cache: {"kind": "first_block", "threshold": 0.05}`) | 44-47 % less time | read back the same, no fault seen |
| Compiled joint blocks (`compile_blocks`) | 1.74 times faster a step (6.75 to 3.88 s), the same memory (33 GB) | the same words in the same hand, strokes placed a little differently (latents' cosine to the eager page 0.984) |
| The joint blocks from a bfloat16 AOTInductor package (`aoti_package`), a sample on the page | 1.5 times a pass (guided 5.43 to 3.73 s, a page 231 to 160 s; the student 5.68 to 3.78 s); built in 12 s, 3.9 MB; on ZeroGPU a fast page 23 to 14-15 s | the same page by eye, the same lines read (PSNR 33-36 dB) |
| A student merged into the weights (`fuse_lora`) instead of beside them | 7-10 % faster a page | the same page by eye (PSNR 31-36 dB) for a student of 400 steps at 1e-4; a short weak student rounds away in bfloat16 |
| MXFP8 joint blocks, compiled (`precision: "mxfp8"`) | 2.41 times (2.80 s a step, 28 GB) | lighter in ink, some letter forms changed (cosine 0.934); not judged against sample pages yet |
| MXFP8 in the text encoder too | 2.34 times, 22 GB | further off (cosine 0.864); not judged yet |
| A distilled student ([MOSS.md](MOSS.md), "Distillation") | 8 unguided passes instead of 56: a 2 MP page in 65-99 s against 315 s | the text as given; the ink as its teacher's |
| The student's LoRA in bfloat16 (`cast_lora`) | 18-27 % faster a pass | the same page, not the same pixels (PSNR 31-33 dB) |
| The RMSNorm without its float32 round trip (in the code, nothing to set) | 7-8 % of a pass | the same numbers but for one element in fifty thousand a rounding step off |

The UniPC and step-cache rows are two pages and one seed: not enough to change a default on. A smaller sample is also
faster (15-32 % a pass) but the page keeps less of the sample's ink and pen, so the sample is given whole. The demo
Space runs on ZeroGPU, whose GPU workers refuse `torch.compile`: it builds a package at start-up on its own GPU (one
long `@spaces.GPU` call, as Hugging Face's ZeroGPU AoTI guide does) and runs every joint block from it. On ZeroGPU the
build first failed in Inductor's autotuning ("Both events must be completed before calculating elapsed time"): the
Space's build waits for each CUDA timing event before reading it (`pagedemo/drawing.py`).

### On Blackwell: what was measured, and what to run (1 Dec 2026)

The table above is the DGX Spark's, two pages and one seed a row. On one RTX PRO 6000 Blackwell (sm_120) the same
options were drawn on 40 held-out pages at 2 MP and every page read back line by line against a reference that guides
every step ([CURATION.md](CURATION.md), E75). What the Spark's rows did not show:

| Option | On Blackwell, 40 pages (12 where said) |
|---|---|
| Guidance over the first half (`guidance_stop: 0.5`) | a quarter faster, and 2 points more characters read wrong (7.5 % against 5.5 %): **not the same page**. Over the first three quarters: no loss measured |
| Compiled joint blocks (`compile_blocks`) | 73.7 to 58.5 s a page in our pipeline; the same read-back |
| An AOTInductor package | 58.2 s: no gain over compiling at load |
| MXFP8 joint blocks | 46.8 s in our pipeline; 0.2-0.8 points worse than bf16 at the same settings, on the edge of what 40 pages show |
| NVFP4 (torchao) | 41.6 s, the handwriting less legible (4 pages) |
| UniPC in 16 steps | 33.5 s, 1.7 points worse than Euler's 28, the paper mottled |
| A first-block step cache (0.06, 0.12, 0.24, with warm-up and a cap on skips) | 24-28 s, 4 points worse |
| The attention kernel (`--attention`) | cuDNN 1 % faster a page than flash; no exact attention kernel is much faster on sm_120 |
| Two pages in one call | no gain: the GPU is 99.9 % busy on one page |

**What to run:** one page a GPU, the model itself guided on every step, Euler 28 steps, guidance 2, 2 MP, drawn by an
SGLang Diffusion server with SageAttention and our plugin (section 13): 60.4-60.7 s a page with no measurable loss,
the same bytes every run. SageAttention is the one change found that is faster and loses nothing; our own pipeline has
no SageAttention, so at the same quality it takes about 75 s a page.

Not measured: more than one GPU (SGLang's roles on different GPUs, the guided and unguided pass on two GPUs), and any
other card than the RTX PRO 6000.

Other engines: vLLM (vLLM-Omni) and TensorRT-LLM's VisualGen have no MOSS-Image model with a sample page; VisualGen's
FP8 and sparse attention kernels are for B200/B300 (sm_100/103), not the RTX PRO 6000 (sm_120).

### The options

The options are fields of `DrawSettings` (`diffu_moss.inference`, applied by `load_pipeline`). Each is off by default,
and with all of them off a page is drawn byte for byte as before. A run's `draw.json` (section 6) and a drawing script
reach every one of them: `diffu-generate` through `--draw-settings <draw.json>` (the file's fields replace the flags'),
a cluster run through its own `--draw-settings`.

| Setting | What it changes | Needs |
|---|---|---|
| `precision="mxfp8"` | The DiT's joint-block projections (q, k, v, o, the gated feed-forward's two matrices: 4.76 B of 5.08 B weights) hold FP8 E4M3 values in blocks of 32, each block sharing one power-of-two scale (OCP MX v1.0), and multiply on the tensor cores through `torch.nn.functional.scaled_mm` (`BlockWise1x32`, `SWIZZLE_32_4_4`, fp32 accumulation). Their weights take ~5.5 GB instead of ~10.2. | A Blackwell GPU: compute capability 10.0 or later (B200 10.0, RTX PRO 6000 12.0, GB10 12.1); refused below that before the model loads |
| `text_encoder_precision="mxfp8"` | The same for the text encoder's decoder-layer projections (6.9 B weights: ~10.1 GB instead of ~16.8; the delta rule's two 32-wide gates, the embeddings, norms and vision tower stay bfloat16) | As above |
| `compile_blocks=True` | The 42 joint blocks compiled once at load (regional `torch.compile`, one full graph, dynamic token count), after any MXFP8 swap, so each layer's input quantization fuses in; the first page pays for the compiling | Any device |
| `aoti_package=<path>.pt2` | The joint blocks run from a package built ahead of time with AOTInductor: nothing is compiled at load. Refused if it was built for another GPU architecture or torch version (before the model loads), or another precision, width or dtype | One package per GPU kind, torch version and precision (`diffu-moss-aoti`); not with `compile_blocks` |
| `sampler="unipc"` | diffusers' multistep UniPC solver steps the sampling grid instead of Euler: as good a page in fewer `steps`, one DiT call a pass a step as before | Any device |
| `cache={"kind": ...}` | A step cache skips the joint blocks at some steps (`diffu_moss.step_cache`): `first_block` (with a `threshold`), `taylorseer`, `magcache`; `magcache_calibration` skips nothing and measures MagCache's ratios | Not with `compile_blocks` |

MXFP8 is meant to run with `compile_blocks` or an `aoti_package`: run eagerly, each layer's input quantization is some
fifteen small kernels, which can cost more than the faster matmul saves. The text encoder is never compiled, so its
MXFP8 mostly saves memory (it encodes two prompts a page, the DiT runs two passes a step). With a hand's adapter
(section 3) the DiT's MXFP8, a package and `compile_blocks` rework the joint blocks' layers, which the adapter's layers
wrap: they are refused unless `fuse_loras` is set, and then work on the merged weights.

A package holds one compiled joint block and no weights (each block hands it its own at every call), so it serves all
42 blocks and any DiT of MOSS-Image's widths, a fine-tune's too. For a Ray cluster: build one per GPU kind on a node of
that kind, with the torch version the workers run, put it where every actor can read it, and give the actors
`DrawSettings(..., precision="mxfp8", aoti_package=Path("<package>"))`.

    python -m diffu_moss.aoti --model <MOSS model dir> --precision mxfp8 --out runs/aoti/moss_mxfp8_sm100.pt2

`python -m diffu_moss.bench_inference` measures the configurations (bf16, MXFP8 in the DiT, MXFP8 in both; each
eager, compiled and packaged; `--config` picks some) on a model directory: seconds per denoising step (CUDA events,
warm), one prompt's encoding, peak memory, load and first step, and the cosine of the first velocity and of the final
latents to bf16's at the same noise, one JSON line each (`--images` keeps every page to look at beside bf16's).

    python -m diffu_moss.bench_inference --model <MOSS model dir> --size 1184x1680 --steps 8 \
        --package-bf16 runs/aoti/moss_bf16_sm100.pt2 --package-mxfp8 runs/aoti/moss_mxfp8_sm100.pt2 \
        --out runs/bench/inference.jsonl --images runs/bench/pages

The eager and compiled configurations are the ones measured above; the bf16 package was measured on the Demo Space's
path (above). An MXFP8 package fails at run time (PyTorch's `isIntList()` assert, open in [TODO.md](../TODO.md)). Inside an AOTInductor package,
`scaled_mm` (torch's `_scaled_mm_v2`) has no C shim and runs through AOTInductor's proxy executor; `torch._scaled_mm`
(v1, which has one) takes the same operands.

### Trying every option on one workstation

Every option tried so far, as one list to run on one RTX PRO 6000 (or any cluster card) with real pages: a template,
its text and a sample, drawn whole at 2 MP by `diffu-generate`, which writes each page's seconds (`seconds` in
`summary.json`, and on its line as it draws) and the page itself to look at. The demo Space's test (section 11) is the
quicker first figure; this one covers everything.

**Setup** (Linux, `uv`, a driver whose `nvidia-smi` shows CUDA 13.0 or later: the workspace's torch is built for 13.0):

    git clone https://github.com/Borg93/diffu2 && cd diffu2 && uv sync
    hf download OpenMOSS-Team/MOSS-Image-Base --revision 85975793d8b3d432f1b6e27f352abaa4c2a4c0d3 \
        --include "text_encoder/*" "tokenizer/*" "vae/*" --local-dir ~/models/MOSS-Image-Base
    hf download Gabriel/diffu-moss-above --revision 3d5d3d966a0d32d4b9573c3d6a6d2324d19bb5a8 \
        --local-dir ~/models/dit/diffu-moss-above
    uv run diffu-moss-init --base ~/models/MOSS-Image-Base --transformer ~/models/dit/diffu-moss-above \
        --out ~/models/moss-above                                    # says "takes a reference image"
    uv run python -m diffu_moss.aoti --model ~/models/moss-above --out ~/models/aoti/moss_bf16.pt2   # for C

**Pages:** a PAGE XML template with its text (the demo Space's "PAGE XML" download of a drawn page is one; a real page
of your own is better) and a sample scan (the Space's `samples/`). The same two pages for every test, two seeds each:

    uv run diffu-generate --model ~/models/moss-above --templates page.xml --text-from page.xml \
        --title "the archive" --reference sample.jpg --reference-caption sample --whole-page --page-megapixels 2 \
        --seed 7 --draw-settings A.json --out runs/speed/A

**The tests**, each a `draw.json` holding its line's fields over the base (A). Keep the second page's seconds (the
first pays for loading and compiling) and look at the pages beside A's and the sample: the ink, the letter forms, the
paper, every line written.

| Test | `draw.json` | Measured so far (Spark, section 12) | Look for |
|---|---|---|---|
| A. base, eager | `{"steps": 28, "guidance_scale": 2.0, "guidance_stop": 0.5}` | the reference | - |
| B. compiled at load | A + `"compile_blocks": true` | 1.74x a step | the same page; the first page slower (compiling) |
| C. compiled package | A + `"aoti_package": "<home>/models/aoti/moss_bf16.pt2"` | 1.5x a pass, nothing compiled at load | the same page |
| D. UniPC, 16 steps | B + `"sampler": "unipc", "steps": 16` | 44-47 % less time | a word garbled, mottled paper (seen on the Spark) |
| E. step cache | A + `"cache": {"kind": "first_block", "threshold": 0.05}` (not with compiling) | 44-47 % less time | faults where steps were skipped |
| F. MXFP8 DiT, compiled | B + `"precision": "mxfp8"` | 2.41x a step | **known fault:** lighter ink, changed letters |
| G. MXFP8 text encoder too | F + `"text_encoder_precision": "mxfp8"` | 2.34x, less memory | further off than F |
| H. guided all the way | A with `"guidance_stop": 1.0` | 26-27 % slower than A | whether A loses anything |

Not testable yet: NVFP4 (no code), an MXFP8 package (fails at run time), the attention kernel (`--attention` of
`diffu-run` only) and the fast mode's student (the Space's fast mode, section 11). Report each test's seconds a page,
the peak memory (`nvidia-smi`), and the card, driver, CUDA and torch versions, into [MOSS_RUNS.md](MOSS_RUNS.md) and
the table of section 11.

## 13. Drawing with SGLang Diffusion: the server, Ray Data, and disaggregated serving

In plain words: SGLang Diffusion is another engine that can run MOSS-Image, as a scribe can work at another
workshop's desk. Out of the box that desk has no stand for the sample page: SGLang's MOSS-Image (sglang 0.5.23,
sgl-project/sglang#44325) draws from a prompt alone. Our plugin, `diffu_sglang_moss` (`packages/sglang_moss`), is
that stand: it adds the sample-page input exactly as our own pipeline reads it. Since 1 Dec 2026 `diffu-run` can
have an SGLang server draw its pages, so a run through SGLang is a whole labelled run: planned, drawn, read back and
written to the page table as in sections 5 to 10.

**This is the route to use on Blackwell cards.** Measured on one RTX PRO 6000 Blackwell (sm_120) on 40 held-out pages
at 2 MP, each page read back line by line (27 Nov to 1 Dec 2026; every number in [CURATION.md](CURATION.md), E75):

| | Seconds a page | Lines read back wrong (CER) |
|---|---|---|
| The reference: SGLang, plain attention, guidance on every step | 72.8 | 5.54 % |
| **The setting to use: SGLang, SageAttention, guidance on every step** | **60.4-60.7** | **5.52-5.63 % (three draws; no measurable loss)** |
| Our own pipeline as run until now (compiled, guidance over the first half) | 58.2 | 7.51 % (2 points worse) |

The setting to use draws the same bytes every time it is run, through every path below.

**How a run is laid out.** Two kinds of process, in two Python environments:

```
run file ──> diffu-run (Ray Data)                         SGLang Diffusion (its own environment)
             plans each page on CPU workers
             each actor sends a page ───── HTTP ────────> draws the page on a GPU
             (prompt, sized sample, size, seed)           one server a GPU, or disaggregated:
             judges and labels the page <── PNG ───────   1 encoder : N denoisers : 1 decoder
             writes pages.lance                           behind one head
```

- **SGLang holds the model and the GPUs.** It runs in its own environment (Python 3.12; it pins other versions of
  diffusers and transformers than the workspace).
- **`diffu-run` holds everything else:** the page planning, the prompt, the sample's sizing, the read-back and the
  labels. Its actors need no GPU for drawing, only for the small model that reads the lines back.
- **Disaggregated** means SGLang's three stages run as separate processes that scale on their own: the encoder reads
  the prompt and the sample (about 1 % of a page's time), the denoiser runs the DiT's 28 steps (about 98 %), the
  decoder turns the result into the image (about 1 %). So a deployment has one encoder, as many denoisers as it has
  GPUs for them, and one decoder. `diffu-run` talks to the head as to one server.

**What is verified, and what is not** (1 Dec 2026, all on one GPU):

| | State |
|---|---|
| One server over HTTP: the page SGLang draws in-process, at the same speed | verified on 40 pages |
| `diffu-run` with the SGLang engine: 40 pages, none failed; three pages byte for byte the pages sent by hand | verified |
| Disaggregated, one of each role on one GPU: the one-process server's pages byte for byte, no time lost | verified on 3 pages |
| Disaggregated with two denoisers behind one head, through `diffu-run` with two actors | verified on 8 pages: 4 a denoiser, every page byte for byte the one server's |
| Roles on different GPUs or machines, and the pages an hour of several denoisers | **not verified** (one free GPU here) |
| The guided and unguided pass of a step on two GPUs at once | not verified |
| Inside diffu-batch | not built: see the end of this section |

### What the plugin changes

Loaded into SGLang by `SGLANG_EXTERNAL_MODEL_PACKAGE=diffu_sglang_moss` (SGLang imports the package in every process
it starts; nothing of SGLang is patched or copied):

- **The sample page is a request field:** SGLang's usual image input, the `image` upload of `POST /v1/images/edits`
  online, `image_path` offline. A request with one runs as SGLang's TI2I task, one without as T2I.
- **A stage encodes it** after the text encoder: the VAE's latent mode, patched 2x2 and normalised by the VAE's
  batch-norm statistics, as `diffu_moss.latents` does. A model whose `transformer/export.json` does not say
  `takes_reference` is refused a sample. In a disaggregated server this stage runs in the encoder role, which the
  plugin therefore gives the VAE too.
- **The DiT reads it** (`DiffuMOSSImageTransformer`, loaded in place of SGLang's): the sample's tokens follow the
  prompt's, laid over the page or above it as the DiT was trained (`reference_place` in its `config.json`), in both
  passes of guidance.
- **Its sampling defaults are ours:** the official demo's negative prompt, the unconditional pass skipping block 22
  from the first step, guidance on every step.
- **Optional:** the DiT's projections in MXFP8 (`DIFFU_SGLANG_DIT_PRECISION=mxfp8` in the server's or the denoiser's
  environment): about 0.3-0.4 points of read-back, on the edge of what 40 pages can show, for a quarter less time
  (46.5 s a page with the blocks compiled, which the plugin no longer does; expect about 7 % more without).

On CPU with a tiny model, SGLang with the plugin draws the same pixels, bit for bit, as our pipeline from the same
prompt, sample and noise (`packages/sglang_moss/tests`).

### Setting up the SGLang environment

Once per machine or image. It needs the CUDA 13.0 toolkit with `nvcc` to build SageAttention (the build runs on the
CPU), a driver that shows CUDA 13.0 or later in `nvidia-smi`, and `uv`.

```bash
ENV=<sglang-env>                                   # a new folder for the environment
export CUDA_HOME=/usr/local/cuda-13.0 PATH=/usr/local/cuda-13.0/bin:$PATH

# 1. SGLang and torch
uv venv --python 3.12 $ENV
printf 'kernels ; sys_platform == "never"\n' > $ENV/overrides.txt     # leave out Hub kernel downloads
uv pip install --python $ENV/bin/python "sglang[diffusion]==0.5.23" "torch==2.14.1" torchvision \
    --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match \
    --overrides $ENV/overrides.txt

# 2. our plugin
uv pip install --python $ENV/bin/python --no-deps -e packages/sglang_moss

# 3. SageAttention 2, built for the card (12.0 is the RTX PRO 6000 Blackwell's architecture, sm_120)
git clone https://github.com/thu-ml/SageAttention <src>/SageAttention        # measured at commit d970424
sed -i 's/-std=c++17/-std=c++20/g' <src>/SageAttention/setup.py              # torch 2.14's headers need C++20
uv pip install --python $ENV/bin/python ninja setuptools wheel
TORCH_CUDA_ARCH_LIST="12.0" MAX_JOBS=16 CUDA_VISIBLE_DEVICES= \
    uv pip install --python $ENV/bin/python --no-build-isolation <src>/SageAttention

# 4. only for a disaggregated server: the engine that passes tensors between the roles
uv pip install --python $ENV/bin/python mooncake-transfer-engine-cuda13==0.3.14

# 5. check, from a folder that is not the SageAttention checkout
cd /tmp && CUDA_VISIBLE_DEVICES= $ENV/bin/python -c "import torch, sageattention, diffu_sglang_moss; from mooncake.engine import TransferEngine; print('ok')"
```

- `packages/sglang_moss/requirements-sglang-0.5.23-cu130.txt` is the exact set of packages the measurements ran on
  (step 1 as a pinned list: `uv pip install -r` it with the same index options).
- The plain `mooncake-transfer-engine` wheel is built for CUDA 12 and fails to import with `libcudart.so.12: cannot
  open shared object file`: install the `-cuda13` one.
- `kernels` is a dependency of sglang that downloads compute kernels from the Hub at run time; MOSS-Image uses none of
  them, so the override leaves it out. Nothing here needs `trust_remote_code`. Set `HF_HUB_OFFLINE=1` and SGLang reads
  the model folder alone.
- On another kind of card, give step 3 that card's architecture. Only sm_120 is measured.

### The two model folders

The same weights, written twice (as links unless `--copy`, so nothing is stored twice on one disk):

```bash
diffu-moss-init --base /models/MOSS-Image-Base --transformer /models/dit/<dit-name> --out /models/moss-<dit-name>
diffu-moss-export-hf /models/moss-<dit-name> --out /models/hf-<dit-name>
```

- `/models/moss-<dit-name>` is the model directory of section 3. `diffu-run` reads its index: whether the model takes
  a sample, and how the sample is sized.
- `/models/hf-<dit-name>` is the Hub's layout (`model_index.json` and one folder per component), which SGLang loads.
  The Base snapshot must hold `scheduler/` besides `text_encoder/`, `tokenizer/` and `vae/` (stage it with
  `hf download OpenMOSS-Team/MOSS-Image-Base scheduler/scheduler_config.json --revision 85975793...`). The DiT's
  `config.json` is rewritten to name `MOSSImageTransformer`, and `export.json` is kept beside the weights. With
  `--copy` the folder is whole, to move to object storage or another volume.

### One server on one GPU

The simplest layout, and the one to try first: one `sglang serve` a GPU.

```bash
CUDA_VISIBLE_DEVICES=<gpu> HF_HUB_OFFLINE=1 SGLANG_EXTERNAL_MODEL_PACKAGE=diffu_sglang_moss \
CUDA_HOME=/usr/local/cuda-13.0 PATH=/usr/local/cuda-13.0/bin:<sglang-env>/bin:$PATH \
<sglang-env>/bin/sglang serve --model-type diffusion --model-path /models/hf-<dit-name> \
    --disable-autocast true \
    --attention-backend sage_attn --component-attention-backends text_encoder=torch_sdpa \
    --warmup-mode off --num-gpus 1 --host 127.0.0.1 --port 30000 --output-path ""

curl -s http://127.0.0.1:30000/health        # answers 200 once the model is loaded, in about a minute
```

| Flag | Why |
|---|---|
| `--disable-autocast true` | the plugin requires it: autocast would change the sample's precision |
| `--attention-backend sage_attn` | SageAttention in the DiT: the 17 % (72.8 to 60.6 s a page), no measurable loss |
| `--component-attention-backends text_encoder=torch_sdpa` | the text encoder has no SageAttention kernel |
| `--warmup-mode off` | no synthetic first request; the first real page is as fast as the rest |
| `--output-path ""` | the server keeps no copy of the pages it draws |
| `CUDA_VISIBLE_DEVICES` | the server sees that GPU alone, as its GPU 0 |

It takes about 38 GB of the GPU's memory at 2 MP. Leave `--enable-torch-compile` off (below). `--host 0.0.0.0` lets
other machines reach it.

### Whole labelled pages through Ray Data: `diffu-run`

With the server up, a run is section 7's, with one field in the draw settings and one option:

```json
{"engine": "sglang", "steps": 28, "guidance_scale": 2.0, "guidance_stop": 1.0}
```

```bash
diffu-run --jobs /data/runs/example.jsonl --draw-settings /data/runs/draw.json \
  --model /models/moss-<dit-name> --out /outputs/<run-name> --page-megapixels 2 \
  --htr-model /models/trocr-base-handwritten-hist-swe-2 --htr-revision "" \
  --gpus 1 --actors-per-gpu 1 --sglang-url http://127.0.0.1:30000
```

- **What an actor does.** It builds what our pipeline's first steps would feed the model
  (`diffu_page.draw.request.page_request`: MOSS's Layout prompt, the sample sized as the model was trained to read it,
  the page's size) and sends it with the page's own noise seed to `POST /v1/images/edits`; it then reads the page back
  line by line and labels it, as a run always does. A page drawn this way is the page the server draws for the same
  request sent by hand, byte for byte.
- **What the draw settings may hold.** The server's request carries the steps and the guidance scale and nothing
  else of how a page is drawn, so with `"engine": "sglang"` these are refused, each by name: `compile_blocks`,
  `precision`, `text_encoder_precision`, `aoti_package`, `sampler`, `cache`, `sampling_shift`,
  `reference_guidance_scale`, `fuse_loras`, `repair_passes`, and a `guidance_stop` other than 1 (the server guides
  every step; the default is still 0.5, so write `"guidance_stop": 1.0`). `--lora` is refused too: the server draws
  with the model it serves.
- **Before anything loads** the run checks that the server answers `/health`, and refuses to start if it does not. A
  page the server fails is a failed row with the server's error; a rerun into the same `--out` draws it again
  (section 10).
- **`--gpus` and `--actors-per-gpu` count the actors, which are now clients.** Each sends one page at a time, so have
  as many actors as the servers can draw pages at once: one for one server, N for a disaggregated head with N
  denoisers (`--gpus 1 --actors-per-gpu N`: the actors then share one GPU for the read-back alone, about 2 GB each).
  More actors than that only queue at the server.
- **One table, one engine.** The two engines draw nearly the same page, not the same pixels, so a run into an `--out`
  drawn by the other engine is refused, as for any other change of the draw settings.
- **On a development machine, not in the image:** started as `uv run diffu-run` from this repository's folder, Ray
  packages the working directory for its workers and can walk a linked data folder without end. Start it with
  `RAY_ENABLE_UV_RUN_RUNTIME_ENV=0`.

Measured (1 Dec): 40 pages against one server, none failed, 60.7 s a page on the actor (median; drawn, read back and
labelled), 41 minutes in all with the model already loaded.

### Disaggregated: one encoder, several denoisers, one decoder

Each role is its own `sglang serve` process; a head takes the HTTP requests and hands each page to a free denoiser.
Tensors pass between the roles through Mooncake (step 4 above), here over TCP. Start the roles one by one, each once
the one before prints its ready line, then the head, as SGLang's own test does
(`multimodal_gen/test/single_test_file/test_disagg_server.py`).

```bash
export HF_HUB_OFFLINE=1 SGLANG_EXTERNAL_MODEL_PACKAGE=diffu_sglang_moss      # every process, the head too
export MC_FORCE_TCP=1 MOONCAKE_PROTOCOL=tcp                                  # Mooncake over TCP, not RDMA
export CUDA_HOME=/usr/local/cuda-13.0 PATH=/usr/local/cuda-13.0/bin:<sglang-env>/bin:$PATH
COMMON="--model-type diffusion --model-path /models/hf-<dit-name> --disable-autocast true \
  --attention-backend sage_attn --component-attention-backends text_encoder=torch_sdpa --warmup-mode off"
HEAD=tcp://<head-host>:31000

# one encoder (the text encoder, and the VAE for the sample page): wait for "Role ENCODER ready"
CUDA_VISIBLE_DEVICES=<gpu A> sglang serve $COMMON --disagg-role encoder --disagg-server-addr $HEAD \
    --scheduler-port 31110 --master-port 31510 --num-gpus 1 --base-gpu-id 0 &

# a denoiser a GPU (the DiT): wait for "Role DENOISER ready" from each
CUDA_VISIBLE_DEVICES=<gpu B> sglang serve $COMMON --disagg-role denoiser --disagg-server-addr $HEAD \
    --scheduler-port 31120 --master-port 31520 --num-gpus 1 --base-gpu-id 0 &
CUDA_VISIBLE_DEVICES=<gpu C> sglang serve $COMMON --disagg-role denoiser --disagg-instance-id 1 \
    --disagg-server-addr $HEAD --scheduler-port 31121 --master-port 31521 --num-gpus 1 --base-gpu-id 0 &

# one decoder (the VAE): wait for "Role DECODER ready"
CUDA_VISIBLE_DEVICES=<gpu A> sglang serve $COMMON --disagg-role decoder --disagg-server-addr $HEAD \
    --scheduler-port 31130 --master-port 31530 --num-gpus 1 --base-gpu-id 0 &

# the head: no GPU; it answers once every role has joined
sglang serve $COMMON --disagg-role server --scheduler-port 31000 --host 0.0.0.0 --port 30000 --output-path "" \
    --encoder-urls "tcp://<host A>:31110" \
    --denoiser-urls "tcp://<host B>:31120;tcp://<host C>:31121" \
    --decoder-urls "tcp://<host A>:31130" --disagg-timeout 1200 &
curl -s http://<head-host>:30000/v1/models                                   # answers once it is up
```

- **Several instances of a role are a semicolon-separated list** in the head's `--encoder-urls`, `--denoiser-urls`
  and `--decoder-urls`. The head hands a page to a free instance (`--disagg-dispatch-policy round_robin`, the
  default, or `max_free_slots`).
- **Ports:** the head binds its `--scheduler-port` and the three after it (31000-31003 here); a role binds its
  `--scheduler-port` for its work and takes its `--master-port` for itself. Give every process its own.
- **Which GPU:** `CUDA_VISIBLE_DEVICES` on each process, with `--base-gpu-id 0`. The encoder and the decoder are
  light (about 17 GB and 2 GB) and share a GPU; a denoiser takes about 12 GB idle and the rest of the 38 GB while it
  draws.
- **`diffu-run` is unchanged:** `--sglang-url http://<head-host>:30000`, and as many actors as there are denoisers
  (above).
- **The first page through each denoiser is slower** only if compile is on; with the setting above it is not.

Measured (1 Dec), one of each role, all four processes on one GPU: with plain attention the pages are the one-process
server's byte for byte (3 pages), at 73.4-74.3 s a page against 72.8-74.0 s, so the split itself costs nothing; the
sample, its placement and the seed survive the hand-over between roles.

#### Several denoisers

Verified on one GPU (1 Dec 2026): one encoder, two denoisers and one decoder behind one head, `diffu-run` with two
actors (`--gpus 1 --actors-per-gpu 2`), 8 pages. None failed, the head handed each denoiser 4 pages, and every page is
the one-server run's byte for byte (read back 5.08 % in both).

- **Give each instance of a role its own `--disagg-instance-id`** (0, 1, 2, ... in the order of the head's list; the
  default is 0 for every process).
- **A denoiser needs a GPU of its own to add anything.** Two on one GPU share it: 131 s a page on each actor, and the
  8 pages took 550 s where one server takes about 490 s. With both drawing they hold 81 GB of the card.
- **Not measured:** denoisers on GPUs of their own, which is where the pages an hour should grow with their number.

### What was measured, and what not to switch on

All on set40 (40 pages, 2 MP, 28 steps, guidance 2), each page from its own noise seed, the read-back paired page by
page with the reference; 40 pages cannot show a loss under about 0.3 points.

| Setting | Seconds a page | Read-back against the reference | |
|---|---|---|---|
| SageAttention, every step guided | 60.4-60.7 | +0.05 points (three draws; -0.17 to +0.26) | **use** |
| Guidance stopped at 0.75 (plain attention) | 63.5 | +0.10 | no measurable loss; no way to ask the server for it over HTTP |
| SageAttention and guidance stopped at 0.75 | 53.7 | +0.34 | on the edge: worse on 21 pages, better on 10 |
| MXFP8 and SageAttention, every step guided | 46.5 | +0.39 | on the edge: worse on 24, better on 6 |
| MXFP8, SageAttention, guidance stopped at 0.75 | 41.2 | +0.53 | a small real loss |
| Guidance stopped at 0.5, any engine or precision | 36.5-58.2 | +1.8 to +2.6 | a clear loss: our pipeline's default until now |

The rows below the first were drawn in-process with the DiT's blocks compiled, which the plugin no longer does (below):
without it SageAttention's row is unchanged and MXFP8's are about 7 % slower. On 12 pages: Cache-DiT (27-29 s, wrong letters), SGLang's FP8 attention `fp8_fa_sm120` (64.5 s, +0.9 points), 24 or
20 steps (a quarter to half a point each), guidance stopped at 0.4 (+6.7 points). No gain: SGLang's quality tiers,
its attention autotune, cuBLASLt, CUDA graphs, a batch of two pages, FlashAttention 4 on sm_120 (slower).

**`torch.compile` is left off.** With SageAttention it adds nothing (60.7 s a page with it, 60.4 s without), costs
two minutes on the first page, and a compiled server does not draw the same pixels from one start to the next (35-40
dB between two runs of one setting). SGLang's MOSS-Image refuses `--enable-torch-compile` as it ships, and the plugin
no longer carries what compiling needed (it, fused QKV, row-wise FP8 and the Cache-DiT mount were removed on 1 Dec
2026; the code as it was is commit `53f4348`).

**The server's 8-bit image.** SGLang turns the drawn image into 8 bits by cutting off the fraction where our pipeline
rounds, so a page from the server is on average half a grey level darker than the same page drawn in-process by
`DiffGenerator` (47-48 dB between them). It is the same drawing.

### A page by hand, and offline

```bash
curl -s http://127.0.0.1:30000/v1/images/edits -F prompt="<the page's prompt>" -F image=@<sample>.png \
    -F size=1104x1808 -F seed=7 -F generator_device=cpu -F num_inference_steps=28 -F guidance_scale=2.0 \
    -F response_format=b64_json -F output_format=png
```

The prompt is MOSS's Layout prompt and the sample is already sized on the 16-px grid (an off-grid sample is refused,
never resized): `diffu-run` makes both; by hand they come from `page_request`. `generator_device=cpu` draws the noise
as our pipeline does (the form's default is `cuda`). The endpoint has no field for a guidance stop.

```python
from sglang.multimodal_gen import DiffGenerator  # in the SGLang environment, SGLANG_EXTERNAL_MODEL_PACKAGE set

generator = DiffGenerator.from_pretrained(
    model_path="/models/hf-<dit-name>", num_gpus=1, disable_autocast=True,
    attention_backend="sage_attn", component_attention_backends={"text_encoder": "torch_sdpa"},
)
result = generator.generate(sampling_params_kwargs={
    "prompt": "<the page's prompt>", "image_path": "<sample on the 16-px grid>.png", "width": 1104, "height": 1808,
    "num_inference_steps": 28, "guidance_scale": 2.0, "seed": 7, "generator_device": "cpu", "save_output": False,
})
pixels = result.samples  # [3, H, W] in [0, 1]
generator.shutdown()
```

`DiffGenerator` starts one process's server only; a disaggregated server is `sglang serve`. Ray Data's built-in
SGLang processor (`ray.data.llm`'s `SGLangEngineProcessorConfig`) drives SGLang's language-model engine with chat
prompts and cannot draw: the route for pages is `diffu-run` above.

### In diffu-batch

Not built yet. diffu-batch's pod runs `diffu-moss-init` and then `diffu-run` with a fixed list of arguments
(`packages/runner/src/diffu_batch_runner/main.py`), on an image built from this repository's inference image, which
holds no SGLang. What it needs, in order:

1. **This repository at `ff47b6d` or later in the inference image** (the SGLang engine of `diffu-run`), built for the
   cluster's architecture. The image diffu-batch pins today is an older fork without it.
2. **The SGLang environment in the image** ("Setting up" above) beside `/opt/venv`: a second Python (3.12), built on
   a stage that has the CUDA 13.0 toolkit, for the cluster's card.
3. **The pod's runner:** after `diffu-moss-init`, write the Hub layout (`diffu-moss-export-hf <model dir> --out
   <work>/hf-model`, links), start `sglang serve` as in "One server on one GPU", wait for `/health`, and add
   `--sglang-url http://127.0.0.1:30000` to `diffu-run`'s arguments when the model file's `draw:` says
   `engine: sglang`; stop the server when `diffu-run` ends. One GPU a pod stays as it is: the server and the actor's
   read-back share it.
4. **A model file** whose `draw:` is `{engine: sglang, steps: 28, guidance_scale: 2.0, guidance_stop: 1.0}`; its
   converter passes `draw:` keys through as they are.
5. **A disaggregated campaign** is a different shape from a pod a GPU: the roles and the head as long-lived services
   (a Deployment a role, the denoisers scaled), and the campaign's pods as CPU clients with `--sglang-url` at the head.
   That waits on the two-GPU measurements above.

### Comparing SGLang with our pipeline on a GPU

`packages/sglang_moss/tests/compare_draw.py` draws one page with both from the same model, prompt, sample and noise,
one after the other (the two models are never in memory together), with PyTorch's attention in both, and writes
`compare.json` (identical or not, largest pixel error, PSNR) and the two images side by side to look at. On a GPU the
two need not be bit for bit: on a GPU SGLang loads its own Qwen3.5 text encoder (on CPU it falls back to
transformers', which ours runs), and its fused kernels take over some of the DiT's elementwise operations.

Measured on the RTX PRO 6000 Blackwell, 30 Nov 2026, with `Gabriel/diffu-moss-above` on set40's first 12 pages at 2 MP,
28 steps, guidance over the first half in both: 26-39 dB between the two engines' pages (32 dB on average), the same
page by eye, and the same read-back (9.1 % against 9.0 %). On the DGX Spark (GB10), 2 Nov 2026, with
`Gabriel/diffu-moss-r6b` (revision `726b9fe`) on one page at 784 x 1280 px and 50 steps: at most 0.00054 apart in a
pixel (PSNR 88.7 dB).

**Ray Serve and vLLM-Omni.** Ray Serve LLM's SGLang server serves chat and completion models over an OpenAI-compatible
API, not image generation; it is the route if a reading model (section 14) is ever served online. vLLM-Omni serves
MOSS-Image text-to-image only.

## 14. Next step: a reading model as a judge in the same pipeline

Planned, not built. The judge today is TrOCR, line by line, inside each draw actor. The next judge reads each whole
drawn page with a vision-language reading model and compares what it reads with the page's ALTO/PAGE labels, as its
own Ray Data stage after drawing, with its own GPU pool: Ray Data LLM's batch processor (vLLM) with structured output,
as in Ray's "Batch inference with structural outputs" example. Its shape, for whoever builds it:

```python
from pydantic import BaseModel
from ray.data.llm import build_processor, vLLMEngineProcessorConfig


class PageReading(BaseModel):
    lines: list[str]  # the page's lines as the model reads them, in reading order


reader = build_processor(
    vLLMEngineProcessorConfig(model_source="<reading model>", concurrency=<GPUs for reading>, batch_size=<n>),
    preprocess=lambda row: {  # the drawn page and a prompt asking for its lines as JSON
        "messages": [{"role": "user", "content": [<the page image>, "Read every line of this page."]}],
        "sampling_params": {"structured_outputs": {"json": PageReading.model_json_schema()}, "temperature": 0},
    },
    postprocess=lambda row: {"id": row["id"], "reading": row["generated_text"]},
)
```

A further stage would compare `reading` with the labels' lines (character error rate per line, numbers read
otherwise) and flag the pages to drop or redraw; the result goes into the table as new columns
(`lance_ray.add_columns`), without rewriting the images.

## 15. Troubleshooting

- **A page's error is `OutOfMemoryError`.** The GPU ran out of memory on that page: run fewer actors per GPU
  (`--actors-per-gpu 1`), draw smaller pages (`--page-megapixels`), and check what else uses the card (`nvidia-smi`).
  The other pages go on; a rerun draws the failed ones again.
- **Actors are killed while loading, or the pod is OOMKilled.** The pod's memory limit is too small for the weights
  passing through host memory (section 8).
- **Attention.** The models call PyTorch's `scaled_dot_product_attention`; PyTorch picks a kernel per call (flash,
  cuDNN, memory-efficient, or the slow math one). Which one runs shows in a profiler trace's kernel names. To rule one
  in or out, `--attention flash|cudnn|efficient|math` allows that kernel alone (a page it cannot take fails with "No
  viable backend for scaled_dot_product_attention"); `auto` is the default. No attention kernels are downloaded at run
  time (no `kernels` package, no hub kernels).
- **"names component folders that are not on this machine".** The model directory was written where the volume is
  mounted elsewhere: write it again on the cluster (section 3).
- **"the adapter 'hand' does not fit this DiT".** The `--lora` folder is no adapter of MOSS-Image's DiT (another
  model's LoRA, a DiT of other widths): its layers are named or shaped otherwise. A hand's adapter is of Base's own DiT
  (section 3).
- **"precision only with the LoRAs fused".** MXFP8, a package or `compile_blocks` with an adapter: set
  `"fuse_loras": true` in `draw.json`.
- **"the HTR model ... is neither a local directory nor in the Hugging Face cache".** Stage the judge and pass
  `--htr-model <dir> --htr-revision ""`.
- **"N templates or reference images are not here".** The inputs volume is not mounted, or not at the paths the run
  file names, on the head; mount it at the same path on every pod.
- **The run waits and no page is drawn.** `kubectl get pods`: GPU workers still pending (no free GPUs, a missing
  toleration or node selector), or still pulling the image. In the Ray dashboard, Ray Data waits for its actor pool.
  If the pool is up but pages are never planned, `--cpus-per-actor` leaves the workers no CPU to plan on.
- **Permission denied reading weights.** Make the volume readable by UID 10001 (section 3).
- **The table is written slowly or has very many files.** Raise `--commit-every`; compact after the run.
- **The draw setting `compile_blocks`.** It compiles with Triton, which needs a C compiler the image leaves out; it is
  not measured on the cluster yet (section 12).
- **"the SGLang server at ... cannot be reached" or "is not healthy".** A run with `"engine": "sglang"` checks the
  server's `/health` before it loads anything: start the server first (section 13) and give its address as the run's
  pods reach it. A disaggregated head answers once every role has joined.
- **"the sglang engine cannot draw with guidance_stop ...".** The server guides every step: write
  `"guidance_stop": 1.0` in `draw.json` (the default is still 0.5), and leave out the speed options of section 12,
  which the server's request cannot carry.
- **`diffu-run` prints "Started a local Ray instance" and then nothing, for minutes.** It was started with `uv run`
  from a repository folder: Ray is packaging the working directory for its workers. Start it with
  `RAY_ENABLE_UV_RUN_RUNTIME_ENV=0`, or as the image does, outside the repository.
- **A disaggregated role dies with `libcudart.so.12: cannot open shared object file`.** The plain Mooncake wheel is
  built for CUDA 12: install `mooncake-transfer-engine-cuda13` in the SGLang environment (section 13).
- **SageAttention does not build ("C++20" errors), or `import sageattention` fails with "partially initialized
  module".** Its `setup.py` asks for C++17 and torch 2.14's headers need C++20 (section 13, step 3); and Python was
  started inside the SageAttention checkout, which shadows the installed package: start it elsewhere.
- **The dashboard or job API needs a token.** With KubeRay 1.6 or newer you can turn on Ray's token authentication
  (`authOptions`, commented in the manifest); KubeRay then hands the token to every pod and the job submitter.

## 16. Checklist

- [ ] KubeRay operator 1.6+ installed; GPU nodes advertise `nvidia.com/gpu`; driver 580+.
- [ ] Image built for the nodes' architecture and pushed: `<registry>/diffu-inference:<tag>`.
- [ ] Models volume holds `MOSS-Image-Base/{text_encoder,tokenizer,vae}` at revision `85975793...`, the DiT folder
      (with `export.json`), the judge at revision `aa79fcb1...`, all readable by UID 10001.
- [ ] Model directory written on the cluster with `diffu-moss-init`, printing "takes a reference image" (or, for a
      hand's adapter, Base's own DiT and the adapter staged: section 3).
- [ ] Inputs volume holds the templates, sample images, run file and draw settings, mounted at the same path on every
      pod.
- [ ] Run file lines are page jobs with unique ids; samples only for a model that takes them.
- [ ] `rayjob.yaml`: image, claims, node selector and tolerations, worker replicas and GPUs, memory and `/dev/shm`,
      `--gpus` = replicas x GPUs, the run file, `--out` on the outputs volume.
- [ ] For the SGLang route (section 13): the SGLang environment with the plugin and SageAttention; the Hub-layout
      folder `/models/hf-<dit-name>` beside the model directory; a server (or a head with its roles) answering
      `/health`; `draw.json` with `"engine": "sglang"` and `"guidance_stop": 1.0`; `--sglang-url`; as many actors as
      pages the servers draw at once.
- [ ] A short run first (section 11): look at a few exported pages beside their real scans before a long run.
- [ ] After a stop: rerun the same command into the same `--out`.
