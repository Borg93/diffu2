# Drawing synthetic archive pages on a KubeRay cluster

This guide is for running the page generator on a Ray cluster on Kubernetes (KubeRay) with several Blackwell GPUs per
node. It assumes no knowledge of this repository. Every value that depends on your site is written as `<placeholder>`;
replace them all (`grep -n '<' deploy/kuberay/*.yaml` lists the ones in the manifests). How Ray Data runs, retries
and fails the stages, and why the code is built the way it is, is in [RAY.md](RAY.md).

The check scripts this guide cites as the source of a number (`runs/htr/sglang_*.sh`, of 1 to 4 Dec 2026) ran once and
were removed from the tree on 12 Dec; they are in the git history, and their log is `runs/htr/guide_check.log`.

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
| `reference_guidance_scale` | 1 | above 1 also pushes toward the sample page (a third pass a step, so slower; no change of hand by eye on 12 swaps, but on windows at 2 every one took the sample's hand: whole pages are not tested yet, [MOSS.md](MOSS.md), "Guidance") |
| `engine` | `ours` | what draws a page: `ours`, this pipeline in each actor; `sglang`, an SGLang Diffusion server the run is given by `--sglang-url` (section 13), which takes the steps and the guidance scale and no other setting of this table |
| `guidance_stop` | 0.5 | the share of the steps after which guidance stops: one pass a step after it. Set 1: the default's half is a quarter faster and read back 2 points worse on 40 pages; 0.75 showed no loss (section 13) |
| `sampling_shift` | MOSS-Image's own, 5 | the timestep shift |
| `max_line_cer` | 0.25 | a line the judge reads with a higher character error rate is tagged `unclear` in the labels |
| `lora_scale` | 1 | how strongly a hand's adapter (`--lora`, section 3) applies: 1 as trained, 0 not at all |
| `fuse_loras` | false | merge the adapter into the DiT's weights at load: no LoRA matmuls a step, but it can no longer be switched |
| `cache`, `compile_blocks`, `precision`, `text_encoder_precision`, `aoti_package` | off | the speed options of section 12 |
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

### The run file and the outputs in an object store (S3)

`--jobs` and `--out` each take a path or an address in an object store (5 Dec 2026):

```bash
diffu-run --jobs s3://<bucket>/runs/example.jsonl --out s3://<bucket>/outputs/<run-name> ...
diffu-run-export --out s3://<bucket>/outputs/<run-name> --to /tmp/look --limit 20
```

- **What is in the store:** the run file, `pages.lance` (the images are in the table, as Blob v2) and `runs/*.json`.
  A run into an address that holds a table resumes it, as section 10 says for a directory.
- **What is not yet:** the templates and the sample images a job names are still files, at the same path on every
  node, and so are the model directories.
- **The store's settings come from the environment**, never from the command line: `AWS_ACCESS_KEY_ID`,
  `AWS_SECRET_ACCESS_KEY`, `AWS_REGION`, and for a store that is not Amazon's (MinIO, Ceph) `AWS_ENDPOINT_URL`,
  with `AWS_ALLOW_HTTP=true` if it is plain HTTP. Lance and Arrow both read them. The driver needs them for the
  table (it alone writes it); every node needs them to read a run file in the store.
- **Measured on a MinIO on the same machine** (not on a real store over a network): the runner's end-to-end test (a
  run file read from the store, three pages drawn into it, a second run resuming it, the pages exported) passes;
  2,000 commits of 64 rows took 57 ms each at first and 147 ms from the 1,000th on, so a long run's commits cost
  nothing beside its pages; a resume reads 128,000 ids from 2,000 fragments in 4 s. `lance.dataset(uri).optimize
  .compact_files()` made the 2,000 fragments one (93 s with images of 2 KB; with real pages it copies every image, so
  compact a finished table once, not during a run) and the images read back after it.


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
Spark) changes the ink and letters and is not judged yet; NVFP4 (torchao, tried on Blackwell) made the handwriting less
legible (section 12).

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
| UniPC in 16 steps instead of Euler in 28 (removed 12 Dec: worse on Blackwell, below) | 44-47 % less time | read back the same; one word garbled and one page's paper mottled |
| A first-block step cache on Euler's 28, threshold 0.05 (removed 12 Dec: worse on Blackwell, below) | 44-47 % less time | read back the same, no fault seen |
| Compiled joint blocks (`compile_blocks`) | 1.74 times faster a step (6.75 to 3.88 s), the same memory (33 GB) | the same words in the same hand, strokes placed a little differently (latents' cosine to the eager page 0.984) |
| The joint blocks from a bfloat16 AOTInductor package (`aoti_package`), a sample on the page | 1.5 times a pass (guided 5.43 to 3.73 s, a page 231 to 160 s; the student 5.68 to 3.78 s); built in 12 s, 3.9 MB; on ZeroGPU a fast page 23 to 14-15 s | the same page by eye, the same lines read (PSNR 33-36 dB) |
| A student merged into the weights (`fuse_lora`) instead of beside them | 7-10 % faster a page | the same page by eye (PSNR 31-36 dB) for a student of 400 steps at 1e-4; a short weak student rounds away in bfloat16 |
| MXFP8 joint blocks, compiled (`precision: "mxfp8"`) | 2.41 times (2.80 s a step, 28 GB) | lighter in ink, some letter forms changed (cosine 0.934); not judged against sample pages yet |
| MXFP8 in the text encoder too | 2.34 times, 22 GB | further off (cosine 0.864); not judged yet |
| A distilled student ([MOSS.md](MOSS.md), "Distillation") | 8 unguided passes instead of 56: a 2 MP page in 65-99 s against 315 s | the text as given; the ink as its teacher's |
| The student's LoRA in bfloat16 (`cast_lora`) | 18-27 % faster a pass | the same page, not the same pixels (PSNR 31-33 dB) |
| The RMSNorm without its float32 round trip (in the code, nothing to set) | 7-8 % of a pass | the same numbers but for one element in fifty thousand a rounding step off |

The UniPC and step-cache rows are two pages and one seed; on 40 pages on Blackwell both read back worse (below), and
both options were removed on 12 Dec 2026 (the code as it was is in the git history). A smaller sample is also
faster (15-32 % a pass) but the page keeps less of the sample's ink and pen, so the sample is given whole. The demo
Space runs on ZeroGPU, whose GPU workers refuse `torch.compile`: it builds a package at start-up on its own GPU (one
long `@spaces.GPU` call, as Hugging Face's ZeroGPU AoTI guide does) and runs every joint block from it. On ZeroGPU the
build first failed in Inductor's autotuning ("Both events must be completed before calculating elapsed time"): the
Space's build waits for each CUDA timing event before reading it (`packages/studio/space/pagedemo/drawing.py`).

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
| UniPC in 16 steps | 33.5 s, 1.7 points worse than Euler's 28, the paper mottled (removed 12 Dec) |
| A first-block step cache (0.06, 0.12, 0.24, with warm-up and a cap on skips) | 24-28 s, 4 points worse (removed 12 Dec) |
| The attention kernel (`--attention`) | cuDNN 1 % faster a page than flash; no exact attention kernel is much faster on sm_120 |
| Two pages in one call | no gain: the GPU is 99.9 % busy on one page |

**What to run:** one page a GPU, the model itself guided on every step, Euler 28 steps, guidance 2, 2 MP, drawn by an
SGLang Diffusion server with SageAttention and our plugin (section 13): 60.4-60.7 s a page with no measurable loss,
the same bytes every run. SageAttention is the one change found that is faster and loses nothing; our own pipeline has
no SageAttention, so at the same quality it takes about 75 s a page.

More than one GPU was measured on 3 Dec (section 13, "More than one GPU, measured": 63 s a page on each of two and
three GPUs; 33.8 s a page with the two passes of a step on a GPU each). Not measured: more than one machine, and any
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
| `cache={"kind": ...}` | A step cache skips the joint blocks at some steps (`diffu_moss.step_cache`): `taylorseer`, `magcache`; `magcache_calibration` skips nothing and measures MagCache's ratios. Neither is measured on pages yet (the first-block cache was, and lost: above) | With `compile_blocks`, each block's own forward is compiled beneath the cache |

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
| D. MXFP8 DiT, compiled | B + `"precision": "mxfp8"` | 2.41x a step | **known fault:** lighter ink, changed letters |
| E. MXFP8 text encoder too | D + `"text_encoder_precision": "mxfp8"` | 2.34x, less memory | further off than D |
| F. guided all the way | A with `"guidance_stop": 1.0` | 26-27 % slower than A | whether A loses anything |

UniPC and the first-block step cache, on this list until 12 Dec, read back worse on Blackwell and were removed. Not
testable this way: an MXFP8 package (fails at run time), the attention kernel (`--attention` of `diffu-run` only) and
the fast mode's student (the Space's fast mode, section 11). Report each test's seconds a page,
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

The setting to use draws the same bytes every time it is run, through every path below. Its seconds are those of
every page after a server's first, whatever the page's size or its prompt's length (the first page of a server
compiles its GPU kernels: 75 s). That holds because the plugin compiles SGLang's norm kernels once; SGLang as
it ships compiles them again for every new page size or prompt length, and a labelled run's pages then take 62 to
64 s each ("What the plugin changes", and "What was measured", below).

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

**What is verified, and what is not** (1 and 3 Dec 2026 on one GPU; the evening of 3 Dec on two and three GPUs of one machine):

| | State |
|---|---|
| One server over HTTP: the page SGLang draws in-process, at the same speed | verified on 40 pages |
| `diffu-run` with the SGLang engine: 40 pages, none failed; three pages byte for byte the pages sent by hand | verified |
| Disaggregated, one of each role on one GPU: the one-process server's pages byte for byte, no time lost | verified on 3 pages |
| Disaggregated with two denoisers behind one head, through `diffu-run` with two actors | verified on 8 pages: 4 a denoiser, every page byte for byte the one server's |
| The image (`.docker/sglang.dockerfile`) run as a pod runs it: one server; and the disaggregated layout as two containers with names and addresses of their own (a front and a further denoiser) | verified 3 Dec: the same pages byte for byte; with the manifest's own launchers under the pods' DNS names, through `diffu-run` with two actors (6 pages, 3 a denoiser, none failed) |
| What happens when a process stops: a process of the front, a denoiser between pages and in the middle of one, a denoiser that is not up, a stop with a page in flight | verified 3 Dec in containers ("When something stops", below) |
| `diffu-run` while its server is away: the front stopped and started again in the middle of a run | verified 3 Dec: 4 pages with two actors, none failed, the same bytes |
| A Kubernetes cluster (`deploy/sglang/`) | **not applied to one**: the manifests' pods are verified as Docker containers only |
| Roles on different GPUs, and the pages an hour of several denoisers | verified 3 Dec on two and on three GPUs of one machine, all 40 test pages each, every page byte for byte the page of 1 Dec ("More than one GPU, measured", below). Different **machines**: not verified |
| The guided and unguided pass of a step on two GPUs at once | verified 3 Dec: 40 pages, the same bytes, 33.8 s a page for 61.8 ("More than one GPU, measured", below) |
| Inside diffu-batch | not built: see the end of this section |

### More than one GPU, measured

3 Dec 2026, three RTX PRO 6000 of one workstation, the image `diffu-sglang:once` in containers run as the manifests'
pods, pages drawn through `diffu-run` (28 steps, guidance 2.0), each compared with the bytes stored on 1 Dec
(`runs/htr/sglang_two_gpu.sh`, `runs/htr/sglang_three_gpu.sh`; log `runs/htr/guide_check.log`).

| Layout | GPUs | Pages | Seconds a page (median) | Pages an hour, the whole run | The same bytes |
|---|---|---|---|---|---|
| One server (`server.yaml`), one actor | 1 | 4 | 61.8 | 53 (58 once it runs) | 4 of 4 |
| Front and one further denoiser (`disaggregated.yaml`), two actors | 2 | 40 | 63.3 | 110 | 40 of 40 |
| Front and two further denoisers, three actors | 3 | 40 | 62.9 | 159 | 40 of 40 |
| Front and one further denoiser, **four** actors | 2 | 12 | 118.7 | 108 | 12 of 12 |
| One server on two GPUs, a pass of each step on each (`--num-gpus 2 --enable-cfg-parallel true`), one actor | 2 | 40 | 33.8 | 104 | 40 of 40 |

- **Each further denoiser adds a GPU of drawing, at no cost a page:** 63 s a page on every GPU with two and with
  three (one server alone: 62). The head handed the pages out evenly (20 and 20; 14, 13 and 13). The whole run's
  pages an hour include the start of Ray and the first page of each denoiser (15 s longer: the kernels' compile);
  over a long campaign two GPUs draw 114 pages an hour and three 172.
- **More actors than denoisers gain nothing:** with two pages at a denoiser at once each takes twice as long
  (119 s). Keep one actor a denoiser.
- **The two passes of a step on a GPU each** (the guided and the unguided pass; SGLang's CFG parallelism, which its
  MOSS-Image pipeline supports and our plugin leaves alone when `guidance_stop` is 1): a page in 33.8 s, 1.83 times
  as fast as on one GPU, the same bytes. Two GPUs then draw 106 pages an hour where two denoisers draw 114: use it
  when one page must come back fast (a person waiting), and denoisers when a campaign must end soon. It is one
  server process (`server.yaml`'s command with the two options and two GPUs in one pod); it is not in the manifests.
- **Memory:** a further denoiser held 14 to 16 GiB of its GPU. The front's GPU, which here also held the run's
  actors (each loads 6 to 8 GiB), reached 92 GiB of 96 with two actors over 40 pages: in a cluster give the actors
  another GPU than the front's, or expect the front's GPU to be full. The server on two GPUs: 53 and 40 GiB.
- **A long run, 6 Dec 2026** (`runs/htr/sglang_soak.sh`; the front on one GPU, one further denoiser on a second, two
  actors, the run file read from and the table written to a MinIO on the same machine): 500 of 500 pages drawn, none
  failed, 250 by each denoiser, 115 pages an hour. A page took 62.2 s at the median and the same in each hundred
  (63.0, 62.3, 61.9, 62.1, 62.1 s; the slowest tenth from 64.1 s). Nothing grew: `diffu-run` held 58.7 to 59.3 GiB
  of host memory, the front 9.9 to 10.7 GiB, the front's GPU 79.8 to 80.3 GiB, the other 33.5 to 38.4 GiB. The
  read-back of the 500 pages: 13,856 lines, mean CER 5.78 %.
- Not measured: roles on different machines (Mooncake over a real network), and more than three GPUs.

### What the plugin changes

Loaded into SGLang by `SGLANG_EXTERNAL_MODEL_PACKAGE=diffu_sglang_moss` (SGLang imports the package in every process
it starts; nothing of SGLang's source is patched or copied):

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
- **SGLang's norm kernels are compiled once, not once a page size** (`norms.py`; `DIFFU_SGLANG_COMPILE_NORMS_ONCE`,
  `1` by default, `0` leaves SGLang's own). SGLang runs the DiT's norms through three Triton kernels that take the
  number of tokens as a compile-time constant, so every page whose prompt length or size the server has not drawn
  before compiles them again in its first step: 7 kernels, about 2.5 s a page. Our 40 test pages are 40 different
  shapes, and a labelled run's pages are nearly all new ones. The plugin jits SGLang's own three functions again with
  the number of tokens passed when the kernel is launched: the same bits and the same launch time on 40 shapes
  (`runs/htr/moss_bench/norm_twins_check.py`), and one compiled kernel for every page. Measured 3 Dec from an empty
  kernel cache, pages 1 to 3 of set40: 60.3, 61.0, 60.9 s with it against 62.3, 63.9, 63.3 s without, the same bytes;
  9 kernels compiled where SGLang's own compiled 34.
- **Optional:** the DiT's projections in MXFP8 (`DIFFU_SGLANG_DIT_PRECISION=mxfp8` in the server's or the denoiser's
  environment): about 0.3-0.4 points of read-back, on the edge of what 40 pages can show, for a quarter less time
  (46.5 s a page with the blocks compiled, which the plugin no longer does; expect about 7 % more without).

On CPU with a tiny model, SGLang with the plugin draws the same pixels, bit for bit, as our pipeline from the same
prompt, sample and noise (`packages/sglang_moss/tests`).

### Setting up the SGLang environment

Once per machine or image, from this repository's folder. It needs the CUDA 13.0 toolkit with `nvcc` to build
SageAttention (the build runs on the CPU), a driver that shows CUDA 13.0 or later in `nvidia-smi`, and `uv`.

```bash
ENV=<sglang-env>                                   # a new folder for the environment
export CUDA_HOME=/usr/local/cuda-13.0 PATH=/usr/local/cuda-13.0/bin:$PATH

# 1. SGLang and torch: the packages the measurements ran on, each at its version
uv venv --python 3.12 $ENV
printf 'kernels ; sys_platform == "never"\n' > $ENV/overrides.txt     # leave out Hub kernel downloads
uv pip install --python $ENV/bin/python -r packages/sglang_moss/requirements-sglang-0.5.23-cu130.txt \
    --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match \
    --prerelease=allow --overrides $ENV/overrides.txt

# 2. our plugin
uv pip install --python $ENV/bin/python --no-deps -e packages/sglang_moss

# 3. SageAttention 2, built for the card (12.0 is the RTX PRO 6000 Blackwell's architecture, sm_120)
git clone https://github.com/thu-ml/SageAttention <src>/SageAttention
git -C <src>/SageAttention checkout d9704247a5139ab4c03bf7fc6b35cc0e2cbb5ea4  # the commit measured (18 Nov 2025)
sed -i 's/-std=c++17/-std=c++20/g' <src>/SageAttention/setup.py              # torch 2.14's headers need C++20
uv pip install --python $ENV/bin/python ninja setuptools wheel
TORCH_CUDA_ARCH_LIST="12.0" MAX_JOBS=16 CUDA_VISIBLE_DEVICES= \
    uv pip install --python $ENV/bin/python --no-build-isolation <src>/SageAttention

# 4. only for a disaggregated server: the engine that passes tensors between the roles
uv pip install --python $ENV/bin/python mooncake-transfer-engine-cuda13==0.3.14

# 5. check, from a folder that is not the SageAttention checkout
cd /tmp && CUDA_VISIBLE_DEVICES= $ENV/bin/python -c "import torch, sageattention, diffu_sglang_moss; from mooncake.engine import TransferEngine; print('ok')"
```

- **Step 1 installs a pinned list, not `sglang[diffusion]==0.5.23` by name.** sglang 0.5.23 depends on a beta of
  `flash-attn-4`, so uv refuses it without `--prerelease=allow` ("No solution found ... pre-releases weren't
  enabled"), and with that option an unpinned install takes the newest pre-release of everything else too: on 3 Dec
  2026 it resolved 26 packages to other versions than the measured ones, 8 of them pre-releases (`safetensors
  0.9.0rc1`, `protobuf 7.37.0rc3` among them). The list is what the measurements ran on, so the option changes nothing
  in it.
- **Step 3 checks out the commit that was measured.** SageAttention's main branch has moved since.
- The plain `mooncake-transfer-engine` wheel is built for CUDA 12 and fails to import with `libcudart.so.12: cannot
  open shared object file`: install the `-cuda13` one.
- `kernels` is a dependency of sglang that downloads compute kernels from the Hub at run time; MOSS-Image uses none of
  them, so the override leaves it out (the measurements ran both with it installed and without: nothing differs).
  Nothing here needs `trust_remote_code`. Set `HF_HUB_OFFLINE=1` and SGLang reads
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
    --warmup-mode off --num-gpus 1 --host 127.0.0.1 --port 30000 --output-path "" --input-save-path ""

curl -s http://127.0.0.1:30000/health        # answers 200 once the model is loaded, in about a minute
```

| Flag | Why |
|---|---|
| `--disable-autocast true` | the plugin requires it: autocast would change the sample's precision |
| `--attention-backend sage_attn` | SageAttention in the DiT: the 17 % (72.8 to 60.6 s a page), no measurable loss |
| `--component-attention-backends text_encoder=torch_sdpa` | the text encoder has no SageAttention kernel |
| `--warmup-mode off` | no synthetic first request; the first real page is as fast as the rest |
| `--output-path ""` | the server keeps no copy of the pages it draws |
| `--input-save-path ""` | nor of the sample pages it is sent: each lies in a temporary folder for the length of its request. Without it every sample is kept for ever in `inputs/uploads` below the folder the server was started in, 2 to 3 MB a page |
| `CUDA_VISIBLE_DEVICES` | the server sees that GPU alone, as its GPU 0 |

It takes 38 to 44 GB of the GPU's memory at 2 MP (46 GB held on the card). Leave `--enable-torch-compile` off
(below). `--host 0.0.0.0` lets other machines reach it.

**The first page of a server is slower when its kernel cache is empty.** SGLang compiles its GPU kernels the first
time a process draws (two with `nvcc`, the rest with Triton: 9 files in all with the plugin) and keeps them in
`~/.cache/sglang` and `~/.cache/sgl_diffusion`: about 15 s more on that one page (75 s for 60 s). Every later page
finds them, whatever its size. A machine that has drawn before starts warm; a container starts with an empty cache
every time (its `~/.cache` is below `/tmp`), which costs those 15 s once a container. Putting the compiled kernels
into the image was tried on 3 Dec and taken out again: it saved the 15 s and nothing else.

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
  `precision`, `text_encoder_precision`, `aoti_package`, `cache`, `sampling_shift`,
  `reference_guidance_scale`, `fuse_loras`, `repair_passes`, and a `guidance_stop` other than 1 (the server guides
  every step; the default is still 0.5, so write `"guidance_stop": 1.0`). `--lora` is refused too: the server draws
  with the model it serves.
- **Before anything loads** the run checks that the server answers `/health`, and refuses to start if it does not. A
  page the server fails is a failed row with the server's error; a rerun into the same `--out` draws it again
  (section 10).
- **A server that is away is waited for.** When no connection to the server opens, or the one a page was sent on
  drops before the reply (a server that starts again does both), the actor sends the page again every 5 s until
  the server takes it, for up to 15 minutes; only then is the page a failed row. Before 3 Dec an actor gave the
  page up at once, so a server that was away for half a minute would have cost every page the actors were handed
  in that time. Measured 3 Dec: the front stopped and started again 42 s into a run of 4 pages with two actors
  (away 66 s); the run ended with 4 pages, none failed, the bytes of 1 Dec. A page's seconds in the table include
  its wait. A page the server *answers* with an error is not sent again: the error is the page's.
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

Each role is its own `sglang serve` process; a head takes the HTTP requests and hands each page to a denoiser. Tensors
pass between the roles through Mooncake (step 4 above), here over TCP.

**The layout to use: a front, and further denoisers.**

```
diffu-run's actors ── HTTP ──> the front, one machine, ONE GPU: head, encoder, decoder, denoiser 0
                                  │ tensors (Mooncake, TCP)
                                  ├──> denoiser 1: a GPU of its own, on any machine
                                  └──> denoiser 2 ...
```

- **The head and the encoder run on one machine.** The head writes a request's sample page to a file and hands the
  encoder the file's *path*, so the two must see one filesystem. With the encoder on another machine every page
  fails with HTTP 500 (`FileNotFoundError` in the encoder's log; found 3 Dec with one container a role). SGLang takes
  a sample inside the request only as a form field, and its form parser refuses a field over 1 MB; a sample page is
  2 to 3 MB.
- **The encoder and the decoder share the front's GPU with a denoiser.** They are about 1 % of a page each: the four
  processes on one GPU draw a page in the time one server does, so a GPU for them alone would be a GPU that draws
  nothing.
- So the front alone is a whole server on one GPU, and each further denoiser adds a GPU of drawing. Disaggregating
  does not make a page faster (measured: the same bytes in the same time). It puts one address in front of every
  GPU, and a further GPU loads the DiT alone (10 GB of weights) where a whole server loads the text encoder too
  (28 GB).

```bash
export HF_HUB_OFFLINE=1 SGLANG_EXTERNAL_MODEL_PACKAGE=diffu_sglang_moss      # every process, the head too
export MC_FORCE_TCP=1 MOONCAKE_PROTOCOL=tcp                                  # Mooncake over TCP, not RDMA
export CUDA_HOME=/usr/local/cuda-13.0 PATH=/usr/local/cuda-13.0/bin:<sglang-env>/bin:$PATH
COMMON="--model-type diffusion --model-path /models/hf-<dit-name> --disable-autocast true \
  --attention-backend sage_attn --component-attention-backends text_encoder=torch_sdpa --warmup-mode off"
FRONT=<front host>                    # the name the other machines reach the front's machine by
HEAD=tcp://$FRONT:31000

# ON THE FRONT'S MACHINE: four processes on one GPU
export CUDA_VISIBLE_DEVICES=<gpu>
sglang serve $COMMON --disagg-role encoder --disagg-instance-id 0 --disagg-server-addr $HEAD \
    --disagg-p2p-hostname $FRONT --scheduler-port 31110 --master-port 31510 --num-gpus 1 --base-gpu-id 0 &
sglang serve $COMMON --disagg-role decoder --disagg-instance-id 0 --disagg-server-addr $HEAD \
    --disagg-p2p-hostname $FRONT --scheduler-port 31130 --master-port 31530 --num-gpus 1 --base-gpu-id 0 &
sglang serve $COMMON --disagg-role denoiser --disagg-instance-id 0 --disagg-server-addr $HEAD \
    --disagg-p2p-hostname $FRONT --scheduler-port 31120 --master-port 31520 --num-gpus 1 --base-gpu-id 0 &
# the head: its lists name each role exactly as the role names itself; the denoisers in the order of their instance ids
sglang serve $COMMON --disagg-role server --scheduler-port 31000 --host 0.0.0.0 --port 30000 \
    --output-path "" --input-save-path "" \
    --encoder-urls "tcp://$FRONT:31110" \
    --denoiser-urls "tcp://$FRONT:31120;tcp://<host B>:31120;tcp://<host C>:31120" \
    --decoder-urls "tcp://$FRONT:31130" --disagg-timeout 600 &

# ON EACH FURTHER MACHINE (B, C, ...): a denoiser a GPU, instance 1, 2, ... in the order of the head's list
CUDA_VISIBLE_DEVICES=<gpu> sglang serve $COMMON --disagg-role denoiser --disagg-instance-id 1 --disagg-server-addr $HEAD \
    --disagg-p2p-hostname <host B> --scheduler-port 31120 --master-port 31520 --num-gpus 1 --base-gpu-id 0 &

curl -s http://$FRONT:30000/v1/models           # answers once the head is up
grep "registered RoleType" <the head's log>     # one line a role: ENCODER[0], DECODER[0], DENOISER[0], DENOISER[1], ...
```

- **Each role is told its own address, and the head's lists repeat it character for character.** A role binds its
  work port on every interface but registers with the head as `tcp://<--disagg-p2p-hostname>:<--scheduler-port>`, and
  the head drops a registration that is not, as a string, in its lists (its log then says `register for role=...
  with unknown work_endpoint=...; dropping registration`). The option's default is `127.0.0.1`, right only when every
  process runs on one machine. The same address is the one the other roles send tensors to (Mooncake, on a port of
  its own choosing in each role), so the machines must reach each other there on any port, and the head on its
  `--scheduler-port` and the three after it.
- **The start order is free** (verified 3 Dec: every process started at once). A role that is up before the head
  waits for it, and the head does not wait for its denoisers: a page handed to one that is not up yet waits there
  and is drawn when the denoiser comes (measured: one came a minute late).
- **`--input-save-path ""` on the head**, as on one server: no sample page is kept. `--output-path ""`: no drawn
  page either.
- **`--disagg-timeout 600` on the head:** the seconds, counted from a page's arrival, after which the head gives
  the page up and answers it with HTTP 500. SGLang's default is an hour. Only a page whose denoiser died under it
  runs into this ("When something stops", below); keep it longer than your slowest denoiser start plus two pages,
  and under the 1800 s `diffu-run` waits for a reply.
- **Several denoisers** are a semicolon-separated list in the head's `--denoiser-urls`. Give each its own
  `--disagg-instance-id`: 0, 1, 2, ... in the order of the list (the default is 0 for every process). Two denoisers
  on one machine with two GPUs: each its own `CUDA_VISIBLE_DEVICES`, `--scheduler-port` and `--master-port`.
- **The head hands the pages out in turn:** each listed denoiser after the other (`--disagg-dispatch-policy
  round_robin`, the default), at most two pages at one denoiser at a time (read in the code). With as many actors
  as denoisers, each denoiser has one page. It goes by its list, not by which denoisers have registered or are
  alive ("When something stops", below): list the denoisers that exist, and no others.
- **Ports:** the head binds its `--scheduler-port` and the three after it (31000-31003 here) and serves HTTP on
  `--port`; a role binds its `--scheduler-port` for its work and takes its `--master-port` for itself.
- **The GPU's memory** at 2 MP pages: the front 32 GB once loaded and 53 GB once it has drawn; a further denoiser
  12 GB and 35 GB.
- **`diffu-run` is unchanged:** `--sglang-url http://<front host>:30000`, and as many actors as there are denoisers
  in all, the front's own included (`--gpus 1 --actors-per-gpu N`).
- **A denoiser needs a GPU of its own to add anything.** Two on one GPU share it: 131 to 136 s a page on each actor.

**When something stops.** A role registers with the head once, when it starts (SGLang 0.5.23 has no heartbeat), and
the head hands its pages to the denoisers of its list by their addresses, registered or not. So nothing has to be
watched, and nothing restarted by hand. Measured 3 Dec with containers of the image on one GPU, a front and one
further denoiser, every page compared byte for byte with 1 Dec's:

| What happens | What was seen | What it costs a run |
|---|---|---|
| One of the front's four processes dies. | The launcher stops the other three and the container ends, not zero, within 2 s. Started again, the front is up and its roles registered in 34 s. | The pages in flight; `diffu-run` waits for the front and sends them again. |
| The front starts again while a run is on (a restart, or a new list of denoisers). | A further denoiser keeps running and needs nothing: it finished the page it had for the head that went, then drew for the new head, which logs only its own three roles as registered and hands it pages all the same. With two actors on 4 pages, the front stopped 42 s in and back 66 s later: 4 pages, none failed, the same bytes. | The pages in flight are sent again; the actors wait meanwhile. |
| A further denoiser dies between pages. | Started again, it registers within 30 s and draws; the same bytes. | Nothing. |
| A further denoiser dies while it draws a page. | No other denoiser draws the page. Its request is answered with HTTP 500 once the head's timeout has passed since the page arrived: 150.0 s after it was sent with the timeout at 150 (the head's log: `DiffusionServer timeout: request ... not completed within 150.0s`). The denoiser, started again at once, had registered 29 s after it was killed, and the two pages after it came out right, one on each denoiser. | One failed row, which a rerun draws; its actor waits out the timeout. |
| A denoiser of the head's list is not up. | The pages handed to it wait for it: one was sent 30 s before its denoiser was started and came 120 s after it was sent, the same bytes. | The wait; past the timeout the page fails as in the row above. |
| A stop is asked for (SIGTERM, as Kubernetes stops a pod). | **One whole server** finishes the page it is drawing, answers it and ends: 54 s after it was asked 20 s into a page, the bytes right. **The front**, idle, ends in 1 to 2 s; with a page in flight it does not end by itself (its denoiser ends at once and its head goes on waiting for the page): killed after the time it was allowed, the page's request left without a reply. **A further denoiser**, idle, ends in 1 to 3 s. | For the front: the pages in flight, which `diffu-run` sends again once it is back. |

Until the timeout has answered a page that died with its denoiser, the front does not end by itself when asked to
stop either (it was killed after the 120 s allowed; once the page was answered, it ended in 1 s).

Measured, all on one GPU. 1 Dec, on the host: one of each role with plain attention draws the one-process server's
pages byte for byte (3 pages) at 73.4-74.3 s a page against 72.8-74.0 s, so the split itself costs nothing; one
encoder, two denoisers and one decoder behind one head, `diffu-run` with two actors, 8 pages: none failed, 4 pages
a denoiser, every page the one-server run's byte for byte (read back 5.08 % in both). 3 Dec, as containers of the
image (a front and one further denoiser, each with a name and an address of its own): all four roles registered
34 s after the start; pages drawn by both denoisers, byte for byte the host's; `diffu-run` with two actors, 4 pages,
none failed, 2 a denoiser, the table's JPEGs byte for byte the 1 Dec run's. The same day with the launchers read out
of `deploy/sglang/disaggregated.yaml` itself and the pods' Kubernetes DNS names as the containers' network names:
registered after 35 s; `diffu-run` with two actors, 6 pages, none failed, 3 a denoiser, byte for byte again.

**The head's other way of handing pages out** (`--disagg-dispatch-policy max_free_slots`: to the denoiser with the
most free places, not to the next in turn) was not run on a GPU. In turn, a page can be handed to a denoiser that
is still busy while another has just become free. With our pages that costs nothing: they take 59.8 to 61.6 s each,
and the two rules, simulated with those times for 2, 4 and 8 denoisers, give the same pages an hour (0.0 to 0.1 %
apart). It would matter for pages of very different sizes (45 to 75 s: 2 to 6 %).

**Not measured:** denoisers on GPUs of their own, which is where the pages an hour should grow with their number,
and Mooncake between machines.

### What was measured, and what not to switch on

All on set40 (40 pages, 2 MP, 28 steps, guidance 2), each page from its own noise seed, the read-back paired page by
page with the reference; 40 pages cannot show a loss under about 0.3 points.

| Setting | Seconds a page | Read-back against the reference | |
|---|---|---|---|
| SageAttention, every step guided | 60.4-60.7 | +0.05 points (three draws; -0.17 to +0.26) | **use** |
| Guidance stopped at 0.75 (plain attention) | 63.5 | +0.10 | no measurable loss; no way to ask the server for it over HTTP |
| SageAttention and guidance stopped at 0.75 | 53.7 | +0.34 | on the edge: worse on 21 pages, better on 10 |
| MXFP8 and SageAttention, every step guided | 46.5 | +0.39 | on the edge: worse on 24, better on 6 |
| ConvRot INT8 (SGLang's op, by the plugin: `DIFFU_SGLANG_DIT_PRECISION=convrot_int8`) and SageAttention, every step guided; over HTTP, 4 Dec | 44.8 | +0.23 (+0.01 to +0.44); against the SageAttention row's own pages +0.17 (-0.06 to +0.42), worse on 18, better on 21; on 120 pairs (the 40 pages from three noise seeds) +0.23 (-0.01 to +0.56), worse on 61, better on 56 | **the fastest that keeps the pages**: a loss of at most a few tenths, faster and closer than MXFP8; experimental (below) |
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

**The norm kernels, and a page the server has not drawn before (3 Dec).** Until 3 Dec every benchmark drew the same
40 pages on a machine whose kernel cache already held them, so no number above shows what SGLang as it ships does on
a new page: it compiles its norm kernels again for that page's number of tokens. Measured from an empty kernel cache
on pages 1 to 3 of set40, each of its own size and prompt length (`runs/htr/sglang_image_gpu7.sh`,
`sglang_image_gpu8.sh`):

| | Seconds a page | A page's first step | Kernels compiled |
|---|---|---|---|
| SGLang's kernels as shipped (`DIFFU_SGLANG_COMPILE_NORMS_ONCE=0`) | 62.3, 63.9, 63.3 | 2.8 to 3.5 s | 34 after four pages |
| **Compiled once (the plugin's default)** | **60.3, 61.0, 60.9** | 1.25 to 1.29 s | 9, all at the server's first page |
| The norms in torch, SGLang's kernels left out (not offered) | 71.8, 72.7 (pages 1 and 2) | 2.2 s | 5 |

All three draw the same bytes. The kernels cannot be left out: 2.52 s a step without them, 2.09 s with. Shipping
compiled kernels inside the image was built and taken out again the same day: it helps only the page shapes shipped.
The "4 % slower in a container" first seen on 3 Dec was this and nothing of Docker's: the host's cache held the
test pages' kernels, a new container's did not (host and container, each with an empty and with a filled cache:
77.8 and 62.6 s, 60.6 and 60.3 s on both).

**The server's 8-bit image.** SGLang turns the drawn image into 8 bits by cutting off the fraction where our pipeline
rounds, so a page from the server is on average half a grey level darker than the same page drawn in-process by
`DiffGenerator` (47-48 dB between them). It is the same drawing.

### SGLang's own docs and skills, against what this section did (read 4 Dec)

Until 4 Dec this section was built from the installed package's code and its `--help`; the wheel ships no docs. On
4 Dec SGLang's docs were read at its main branch (commit `f5fc5e2`, the day's): the 33 pages of
`docs/docs/sglang-diffusion`, the cookbook page of MOSS-Image (`docs/cookbook/diffusion/OpenMOSS/MOSS-Image.mdx`)
and the 32 agent skills of `.agents/skills`, which are now in this repository's `.claude/skills` (their source and
the 16 that carry a local caution: `.claude/skills/NOTICE-sglang.txt`). The docs describe main; what the installed
0.5.23 has was checked in its `--help` and code, and is said row by row.

| The docs offer | In our 0.5.23 | Where this section stands |
|---|---|---|
| Attention backends, the quality tiers, `torch.compile`, CUDA graphs, batching, Cache-DiT, FP8 attention, MXFP8, the two guidance passes on two GPUs, the head's `max_free_slots` | yes | **measured before** (the tables above). The docs agree where they give numbers: the cookbook's own batching of MOSS-Image at 1024 x 1024 is "essentially unchanged" (0.293 to 0.296 images a second on an H200), and SageAttention is "lossy ... validate quality on your workload", which the read-back did (+0.05 points) |
| `--quantization convrot_int8`: 8-bit weights and activations made at load time, with kernels for our card's architecture (12.0); 1.19 to 1.32 times on Qwen-Image, "not bit-exact", "other BF16 DiTs load but are not quality-validated" | the flag is there and SGLang's MOSS-Image DiT refuses it at load: "MOSSImage DiT quantization is not implemented" | **measured 4 Dec through the plugin**, which puts the same op on the DiT's 252 joint-block projections itself (`DIFFU_SGLANG_DIT_PRECISION=convrot_int8`, as it does MXFP8): 44.8 s a page against 60.9 s (1.36 times; 80 against 59 pages an hour), read-back CER 0.0577 against 0.0560. **On 80 more pairs** (the 40 pages drawn again from two other noise seeds by each server, on GPU 1, `runs/htr/sglang_convrot_more.sh`): 45.4 s against 60.4 and 60.1 s, CER 0.0551 against 0.0527 and 0.0581 against 0.0553. All 120 pairs: +0.23 points (95 % -0.01 to +0.56), ConvRot worse on 61 and better on 56, the median page +0.03. One pair carries +15 of the mean's points (0.10 to 0.26): the two pages look the same and the reader loses its place on ConvRot's; without it the mean is +0.10. Two bf16 pages of one text from two seeds differ by 2.6 points on average, a ConvRot page from its bf16 page of the same seed by 0.7. On random data the layer's error is 1.2 % of the output (MXFP8's 4.0 %) and it is the faster of the two. Weights are converted at load in seconds; the op was already built on this machine |
| `--dp-size N`: N whole servers on N GPUs behind one port, pages in turn, nothing passed between them | yes | **not measured.** On one machine it would do what the front and its further denoisers do with one process tree and no Mooncake; it needs a second GPU |
| Sequence parallelism (`--ulysses-degree`; the cookbook: it must divide the DiT's 24 heads) | yes | not measured, and not for our aim: it makes one page faster on several GPUs (the docs' own 1.42 times on two), where two servers draw 2.0 times the pages |
| `--strict-ports`: a taken port ends the start instead of the server moving to another | yes | **tested 4 Dec, now in both manifests.** No cost (60.9 s a page, the bytes of 1 Dec; the split layout 60.5 and 64.9 s, same bytes). It checks the HTTP port and the scheduler's port, which is 5555 unless `--scheduler-port` names it: on dmlpai01 another user's process has 5555 and the strict start ended there, so the manifests name it. Without the option a second server on a taken 30087 served on 30129 without a word to its client, and a decoder on a taken 31130 moved to 31172, where the head refused it ("unknown work_endpoint ... dropping registration") and it sat idle holding 27 GB |
| `--enable-metrics` and `GET /metrics` (Prometheus: pages waiting, pages in work, a page's seconds, each stage's host seconds); on a disaggregated server each role's own `--port` as well as the head's | yes | **tested 4 Dec, now in both manifests** (the head's in the split layout). No cost. It gives `sglang:diffusion_num_queue_reqs` and `_num_running_reqs` (the queue an autoscaler reads), `diffusion_request_latency_seconds`, `diffusion_queue_time_seconds`, `diffusion_stage_host_latency_seconds` a stage, `diffusion_requests_total` by status, each labelled with its role |
| `/health_generate` | yes | of no use as a probe for a denoiser that hangs: on the diffusion server it is "a compatibility alias for `/health`" and draws nothing |
| "The head inlines locally uploaded reference files" (the roles need not share the head's files) | only when the encoder is split in two (FLUX.3's layout), in 0.5.23 and on main alike (`orchestrator.py`: `if self._input_role == RoleType.PROMPT_ENCODER`) | no change: with one encoder role, as MOSS-Image has, the head and its encoder still share a filesystem, which the front does |
| Stage deployments (`--stage-deployment`), `--request-time-limit`, progressive resolution, pipeline parallelism | no, and not in the release after it either (1.0.0, below): main only | not tried |
| Request dumps, crash dumps, `/start_profile`, `/v1/loads` (the incident-triage skill) | no: they are the LLM server's. The diffusion server answers `/health`, `/liveness`, `/health_generate`, `/metrics`, `/server_info`, `/model_info` | the failing request is kept on our side instead: a failed row of `diffu-run` holds everything that draws the page again. The skill's bundle script (`incident_artifact_tool.py collect-bundle`) does save `/health`, `/server_info`, `/model_info` and `/metrics` of our server (tried 4 Dec), but its summary reads the LLM server's metric names and reports "requests=0" |

**The norm kernels.** SGLang's own rule for a kernel (skill `add-jit-kernel`): "a value that only feeds arithmetic
... is passed at run time, so one module serves every value and nothing extra is compiled". The MOSS-Image norm
kernels break it (the number of rows is a compile-time constant), which is what `DIFFU_SGLANG_COMPILE_NORMS_ONCE`
repairs. On main the constants are still there (`rmsnorm_cast_before_weight_bitexact.py`, `M: tl.constexpr`), and
no issue upstream names it (searched 4 Dec).

**SGLang 1.0.0 (released 1 Dec; tried 4 Dec on the CPU only): we stay on 0.5.23.** It installs by name without the
pre-release option (`uv pip install "sglang[diffusion]==1.0.0"` with the cu130 index: torch, transformers and
diffusers at the versions of our list). Its `sglang serve --help` has one flag 0.5.23 has not
(`--enable-attention-backend-autotune`) and lacks eight that 0.5.23 has, among them `--disagg-instance-id`, which
`deploy/sglang/disaggregated.yaml` passes. The plugin imports, and its first CPU test fails: SGLang's MOSS-Image
stage now hands the DiT a `fuse_qkv` argument (`DiffuMOSSImageTransformer.forward() got an unexpected keyword
argument 'fuse_qkv'`). So the plugin's DiT and the disaggregated launcher would have to be changed before anything
can be measured on it, and nothing this section needs is in it: the docs' newer features above are on main, not in
1.0.0. To see the help it needs a GPU it may start CUDA on (`CUDA_VISIBLE_DEVICES=` ends it with "No CUDA GPUs are
available"). The environment is `/mnt/scratch/gabriel/envs/sglang_100`.

**When a server crashes or hangs** (skills `debug-cuda-crash`, `debug-distributed-hang`; run 4 Dec on GPU 2,
`runs/htr/sglang_docs_check_gpu.sh`):

- **Which call was the last.** `SGLANG_KERNEL_API_LOGLEVEL=3` with `SGLANG_KERNEL_API_LOGDEST=<file>_%i.log` writes
  each kernel call's shapes, one file a process. It can stay on while hunting: a page took 59.6 s with it (60.4
  without), the same bytes, 28,340 calls and 25 MB of log a page (the norm kernels, the gated residual, SageAttention,
  the linears). Level 5 adds NaN counts; level 10 writes the tensors themselves.
- **Where a hung process stands.** `py-spy dump --pid` (a static binary, `/mnt/scratch/gabriel/envs/pyspy`). On the
  host it is refused for a process that is not its child (`ptrace_scope` 1). In a container it works as root with
  the capability (`docker exec -u 0`, the container started with `--cap-add SYS_PTRACE`), and is refused as the
  image's user 10001 with the capability, and as root without it. Never `--privileged`.
- **Which GPU kernel is stuck: the last resort, it ends the process.** With `CUDA_ENABLE_USER_TRIGGERED_COREDUMP=1`,
  `CUDA_COREDUMP_PIPE` and `CUDA_COREDUMP_FILE` set before the start, a write to the pipe makes the dump in under a
  second, and `cuda-gdb --batch -ex "target cudacore <file>"` names the kernel in flight (on a test process: cuBLAS's
  `sgemm`, its grid and block; 63 MB with the skill's flags). The process does not go on: it aborts (exit 134), and
  with `skip_abort` added to `CUDA_COREDUMP_GENERATION_FLAGS` the kernel in flight fails instead ("unspecified launch
  failure"). Our server was drawing a page when asked: the page was lost and the server gone. Ask the process that
  holds the GPU memory (the worker, not `sglang serve`'s first process, whose dump holds "No CUDA kernels").
- **Which GPU kernel failed, when the GPU itself reports an error: safe to leave on.** `SGLANG_CUDA_COREDUMP=1` with
  `SGLANG_CUDA_COREDUMP_DIR=<folder>` (the incident-triage skill's reference; in 0.5.23, and the diffusion worker
  takes it: it imports `sglang.srt.environ`, which sets NVIDIA's `CUDA_ENABLE_COREDUMP_ON_EXCEPTION` and the dump's
  file before CUDA starts). Nothing happens until a GPU error. Tried 4 Dec with a deliberate one (an index out of
  range) in a process started as the worker is: a 42 MB dump in the folder, in which `cuda-gdb` names the kernel
  (`indexSelectSmallIndex`, "Assertion failed"), and the process aborted (exit 134), as it would have ended on the
  error anyway. With the whole server (GPU 1, 4 Dec) the switch changes nothing while all is well: the bytes of
  1 Dec, 60.6 s a page, no dump; it is in `deploy/sglang/server.yaml`. Without the folder named the dumps go to
  `/tmp/sglang_cuda_coredumps`, which a pod loses with its container.
- **Stopping.** SIGTERM, as Kubernetes sends: a role of a split server ended 4 s after it, and had not ended 9
  minutes after SIGINT (Ctrl-C). Then wait for the GPU memory to be given back: "SIGKILL alone ... leaves its GPU
  memory charged to the dead process".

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

### On Kubernetes

`deploy/sglang/` holds the two layouts as plain manifests, and a README that is the step by step for a cluster: the
image, what must exist first, the placeholders, applying, scaling, what happens when something stops, pointing a run
at it, and what is verified.

- **`server.yaml`**: a Deployment of N replicas, each one `sglang serve` on one GPU with the setting to use, and a
  Service in front. Readiness is `GET /health`.
- **`disaggregated.yaml`**: the layout above. One StatefulSet for the front (one pod, one container, one GPU: the
  head, the encoder, the decoder and denoiser 0 as four processes) and one for the further denoisers (a pod and a GPU
  each), behind headless Services that give every pod a stable DNS name, which each role passes as
  `--disagg-p2p-hostname`; and the Service `diffu-sglang-disagg` at the head, for the run. Scaling the denoisers is
  two numbers in the file that must agree.

Both run the image that `.docker/sglang.dockerfile` builds (`<registry>/diffu-sglang:<tag>`: this section's
environment step for step, 17.9 GB, no weights) and read `/models/hf-<dit-name>` from the models volume. The RayJob
of section 7 changes in three places: the draw settings say `"engine": "sglang"`, the entrypoint adds `--sglang-url`
at the Service, and the workers need one GPU in all, for the read-back, with as many actors as replicas or denoisers
(`--gpus 1 --actors-per-gpu N`).

**Not applied to a cluster.** Every pod of both files is verified as a Docker container of the image with the pod's
settings; the disaggregated file's two launchers were read out of the file itself and run under the pods' DNS names
(3 Dec, one machine, one GPU). What only a cluster can show is listed in the README: the kubelet's restarts, the
probes' timing, a NetworkPolicy, the device plugin, and more than one GPU.

### In diffu-batch

Not built yet. diffu-batch's pod runs `diffu-moss-init` and then `diffu-run` with a fixed list of arguments
(`packages/runner/src/diffu_batch_runner/main.py` in diffu-batch's own repository, not this one), on an image built
from this repository's inference image, which holds no SGLang. Two ways in; the first is the one `deploy/sglang/` is
written for.

**A campaign as clients of long-lived servers.** The servers are applied once (`disaggregated.yaml` or
`server.yaml`) and stay up; a campaign's pods draw nothing themselves. It needs:

1. **This repository at `125796d` or later in the inference image** (the SGLang engine of `diffu-run`), built for the
   cluster's architecture. The image diffu-batch pins today is an older fork without it.
2. **The pod's runner** adding `--sglang-url <the Service>` to `diffu-run`'s arguments when the model file's `draw:`
   says `engine: sglang`, with as many actors as the servers draw pages at once (`--gpus 1 --actors-per-gpu N`).
3. **A model file** whose `draw:` is `{engine: sglang, steps: 28, guidance_scale: 2.0, guidance_stop: 1.0}`; its
   converter passes `draw:` keys through as they are.
4. **One GPU among the campaign's pods**, for the read-back (about 2 GB an actor); none for drawing.

**A server inside each pod** (a pod a GPU, as diffu-batch runs today). The pod's one GPU is then shared by the server
and the read-back, so both must be in one container (the device plugin hands two containers of a pod different GPUs
unless the cluster shares them by time-slicing): the SGLang environment as a second Python beside `/opt/venv` in the
inference image ("Setting up" above, on a stage that has the CUDA 13.0 toolkit), and the runner writing the Hub
layout (`diffu-moss-export-hf <model dir> --out <work>/hf-model`), starting `sglang serve` as in "One server on one
GPU", waiting for `/health`, and stopping it when `diffu-run` ends.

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
