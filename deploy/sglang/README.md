# SGLang Diffusion on Kubernetes

Two ways to run the SGLang Diffusion servers that `diffu-run` (Ray Data) sends its pages to. The setting is the one
`docs/INFERENCE.md`, section 13, arrived at: bf16, SageAttention in the DiT, guidance on every step, no compile;
about 61 s a page on an RTX PRO 6000 Blackwell, the pages not measurably different from the reference pipeline's.

**Nothing here has been applied to a cluster.** What is verified is each pod of these files run as a Docker
container of the image, with the pod's settings (the image's user, a read-only root, no capability, `/tmp` and
`/dev/shm` mounted), on one machine with one GPU, on 3 Dec 2026. See "Verified, and not" at the end.

| File | What it runs | Use it when |
|---|---|---|
| `server.yaml` | N whole servers (a Deployment), each one `sglang serve` on one GPU, and the Service `diffu-sglang`. | You want the simplest thing. Try this first. |
| `disaggregated.yaml` | One **front** (the head, the encoder, the decoder and one denoiser, on one GPU) and N further **denoisers** (one GPU each), behind the Service `diffu-sglang-disagg`. | You want one address in front of every GPU, with the head handing each page to a denoiser that is free. |

Both draw on **every** GPU they are given: G GPUs draw about G pages a minute (measured 3 Dec with the disaggregated
layout: 110 pages an hour on two GPUs and 159 on three over 40 pages, 63 s a page on each, the same bytes; one
GPU: 58). Disaggregating does not make a page
faster (measured: the same bytes in the same time); what it changes is who spreads the work (the head, a request at
a time, instead of kube-proxy, a connection at a time) and what a further GPU has to load (the DiT alone, 10 GB of
weights, instead of the text encoder too, 28 GB).

## The layout of `disaggregated.yaml`, and why it is not one pod a role

```
                      diffu-run's actors (Ray Data), one page at a time each
                                        │  HTTP, port 30000
              ┌─────────────────────────▼──────────────────────────┐
  one pod,    │  front: head ── encoder ── decoder ── denoiser 0   │   one GPU
  one container└───────────┬──────────────────────────┬────────────┘
                           │ tensors (Mooncake, TCP)  │
                ┌──────────▼─────────┐     ┌──────────▼─────────┐
                │  denoiser pod 0    │ ... │  denoiser pod N-1  │   one GPU each
                └────────────────────┘     └────────────────────┘
```

- **The head and the encoder must share a filesystem.** The head writes the sample page of a request to a file and
  hands the encoder the file's *path*. With the encoder in another pod every page fails with HTTP 500
  (`FileNotFoundError` in the encoder's log; found 3 Dec with one container a role). SGLang takes a sample inside
  the request only as a form field, and its form parser refuses a field over 1 MB; a sample page is 2 to 3 MB.
- **The encoder and the decoder are about 1 % of a page each.** Kubernetes hands a container whole GPUs, and two
  containers never the same one, so as pods of their own each would hold a GPU that could draw pages. As processes
  of one container they share one GPU with a denoiser: the all-on-one-GPU layout measured on 1 Dec.
- So the front alone is a whole server on one GPU (`replicas: 0` denoisers and `EXTRA_DENOISERS: "0"` works), and
  every further denoiser pod adds one GPU of drawing.

## The image

`<registry>/diffu-sglang:<tag>` is built from `.docker/sglang.dockerfile`, from the repository's root:

```bash
docker buildx build -f .docker/sglang.dockerfile --platform linux/amd64 \
  --build-arg BUILD_DATE=$(date -u +%FT%TZ) --build-arg VCS_REF=$(git rev-parse HEAD) \
  --build-arg VERSION=$(git describe --always) -t <registry>/diffu-sglang:<tag> .
docker push <registry>/diffu-sglang:<tag>
```

About 10 minutes and 17.9 GB. It holds section 13's environment, step for step: Python 3.12, `sglang[diffusion]`
0.5.23 with torch 2.14.1 for CUDA 13.0, the `diffu_sglang_moss` plugin, SageAttention 2 built for the Blackwell
card (`sm_120`; another kind of card needs another build, `SAGE_CUDA_ARCH`), Mooncake 0.3.14, and the CUDA 13.0
compiler. No model weights. Things to know:

- It sets what every process needs, so the manifests do not: `HF_HUB_OFFLINE=1`,
  `SGLANG_EXTERNAL_MODEL_PACKAGE=diffu_sglang_moss`, `MC_FORCE_TCP=1`, `MOONCAKE_PROTOCOL=tcp`, `OMP_NUM_THREADS=8`,
  `HOME=/tmp`. It runs as UID 10001 and its entrypoint is `tini`; the manifests give `args:` only, so that it stays.
- It runs under a read-only root. `/tmp` must be writable **and allow execution** (an `emptyDir` does): SGLang
  compiles its GPU kernels there the first time a process draws, which makes a pod's first page about 15 s slower
  (75 s for 60 s). Every later page finds them, whatever its size or its prompt's length: the plugin compiles
  SGLang's norm kernels once, where SGLang as it ships compiles them again for every new page shape, 2.5 s a page
  (INFERENCE.md, section 13, "What was measured"). A pod that starts again compiles them again. Should an SGLang
  upgrade change those kernels, the server refuses to load the DiT with a message that names the way out:
  `DIFFU_SGLANG_COMPILE_NORMS_ONCE=0` in the pod's `env:` runs SGLang's own.
- The plugin is a layer of its own, after the environment's: a change to `packages/sglang_moss` rebuilds and pushes
  kilobytes, not the environment's 11 GB.
- The nodes need an NVIDIA driver for CUDA 13 (580 or newer) and the NVIDIA device plugin. Mooncake links the
  driver's `libcuda.so.1`: a container without a GPU cannot load it, so every pod here asks for one.

## What must exist first

- **The volumes** of `deploy/kuberay/volumes.yaml`, the models staged by `deploy/kuberay/stage-models.yaml`, plus
  what that Job does not stage: Base's `scheduler/` and the Hub layout SGLang loads. In a pod of the *inference*
  image that mounts the models volume read-write **at `/models`**:

  ```bash
  hf download OpenMOSS-Team/MOSS-Image-Base scheduler/scheduler_config.json \
    --revision 85975793d8b3d432f1b6e27f352abaa4c2a4c0d3 --local-dir /models/MOSS-Image-Base
  diffu-moss-export-hf /models/moss-<dit-name> --out /models/hf-<dit-name>
  ```

  The Hub layout is a folder of links to **absolute** paths. Write it where the servers will read it (`/models`
  in both), or its links point nowhere; `--copy` writes whole files instead (27 GB more).

## Placeholders to fill

- `<namespace>`, `<registry>/diffu-sglang:<tag>`, `<gpu node label>: <value>`, as in `deploy/kuberay/`.
- `<dit-name>`: the model, so that `/models/hf-<dit-name>` is the Hub layout.
- `<servers>` (`server.yaml`): the replicas, one GPU each.
- CPUs and memory a pod: not measured. The weights pass through host memory while they load: about 28 GB for a
  server or the front, 10 GB for a further denoiser. Start from 64 GiB and 8 CPUs for a server, 96 GiB and 16 CPUs
  for the front (four processes), 32 GiB and 8 CPUs for a further denoiser.
- GPU memory, measured at 2 MP pages: a server 46 GB, the front about 54 GB, a further denoiser 35 GB.
- If the cluster's DNS domain is not `cluster.local`, change `CLUSTER_DOMAIN` in both workloads of
  `disaggregated.yaml`.

## Apply

The simple layout:

```bash
kubectl -n <namespace> apply -f deploy/sglang/server.yaml
kubectl -n <namespace> rollout status deployment/diffu-sglang --timeout=15m
```

The disaggregated layout, all of it at once (the order does not matter: a role that starts before the head waits
for it, and the head does not wait for its denoisers):

```bash
kubectl -n <namespace> apply -f deploy/sglang/disaggregated.yaml
kubectl -n <namespace> rollout status statefulset/diffu-sglang-front --timeout=20m
kubectl -n <namespace> logs diffu-sglang-front-0 | grep "registered RoleType"
```

The last command must show one line for `ENCODER[0]`, one for `DECODER[0]`, and one `DENOISER[n]` for the front's
own (0) and for every further denoiser pod. On the workstation that takes 34 s from the start. A line with
`dropping registration` means a role's name is not, character for character, one in the head's lists.

**Scaling the denoisers** is two numbers in `disaggregated.yaml` that must agree, both marked `SCALING` in the
file: the denoiser StatefulSet's `replicas`, and `EXTRA_DENOISERS` in the front. Edit both to the number of
*further* denoisers (GPUs beyond the front's own), and apply the file again:

```bash
kubectl -n <namespace> apply -f deploy/sglang/disaggregated.yaml
kubectl -n <namespace> rollout status statefulset/diffu-sglang-front --timeout=20m
kubectl -n <namespace> logs diffu-sglang-front-0 | grep "registered RoleType"     # one DENOISER[n] a denoiser
```

The head's list of denoisers is fixed when it starts, so the changed number starts the front again; the denoisers
keep running and are handed pages again once the head is up ("When something stops"). **Keep the two numbers
equal.** A denoiser pod the head was not told of is dropped (`dropping registration` in the front's log) and its
GPU stands idle. A denoiser the head was told of but that does not exist is handed its share of the pages all the
same, and they wait for it (measured: a page waited until its denoiser came). A page that has waited
`PAGE_TIMEOUT_SECONDS` (600 in this file) is answered with HTTP 500.

## When something stops

Nothing has to be watched, and nothing restarted by hand: Kubernetes starts a pod's container again, and the roles
find each other. A role registers with the head once, when it starts (SGLang 0.5.23 has no heartbeat), and the head
hands its pages to the denoisers of its list by their addresses, registered or not. All of this is measured, in
containers run as the pods (3 Dec, one GPU), every page compared byte for byte with 1 Dec's:

| What happens | What you see | What it costs a run |
|---|---|---|
| A process of the front dies (the head, the encoder, the decoder or its denoiser). | The front's launcher stops the other three and the container ends, not zero, within 2 s: Kubernetes starts the front whole again. Up and registered 34 s after its start on the workstation. | The pages in flight. `diffu-run` waits for the front and sends them again. |
| The front starts again while a run is on (a restart, or a changed `EXTRA_DENOISERS`). | The denoiser pods keep running and need nothing. One finished the page it had for the head that went, then drew for the new head. The new head's log shows only its own three roles as `registered`; it hands the others pages all the same. Run on it: two actors, 4 pages, the front stopped 42 s in and back 66 s later: 4 pages, none failed, the same bytes. | The pages in flight are sent again; the actors wait meanwhile. |
| A denoiser pod dies between pages. | Started again, it registers within 30 s and draws. | Nothing. |
| A denoiser pod dies while it draws a page. | No other denoiser draws that page. Its request is answered with HTTP 500 when `PAGE_TIMEOUT_SECONDS` have passed since the page arrived (measured with 150: after 150.0 s; the front's log says `DiffusionServer timeout: request ... not completed within 150.0s`). The pod, started again at once, had registered 29 s after it was killed; the pages after it came out right, on both denoisers. | One failed row; its actor waits out the timeout, then draws on. A rerun into the same `--out` draws the page. |
| A denoiser the head lists does not exist (the two SCALING numbers disagree). | The pages handed to it wait for it; after `PAGE_TIMEOUT_SECONDS` each fails with HTTP 500. | Every Nth page, until the numbers agree. |
| A pod is asked to stop (SIGTERM). | **`server.yaml`'s server** finishes the page it is drawing, answers it and ends (54 s after it was asked 20 s into a page): its 120 s are for that. **The front**, idle, ends in 1 to 2 s. With a page in flight it does not end by itself (its denoiser ends at once, its head goes on waiting for the page) and is killed when its 30 s are over; the page is lost either way, which is why the time is short. **A denoiser pod**, idle, ends in 1 to 3 s. | For the front: the pages in flight, sent again by `diffu-run`. |

`PAGE_TIMEOUT_SECONDS` (the front's `env:`, SGLang's `--disagg-timeout`) is counted from a page's arrival at the
head. Only a page whose denoiser died under it should ever reach it. Keep it longer than your slowest denoiser start
plus two pages (600 here: a page takes 60 s, 75 s as a pod's first), and under the 1800 s `diffu-run` waits.

## Pointing a run at it

The run is `deploy/kuberay/rayjob.yaml` with three changes:

- `draw.json` is `{"engine": "sglang", "steps": 28, "guidance_scale": 2.0, "guidance_stop": 1.0}`.
- The entrypoint adds `--sglang-url http://diffu-sglang.<namespace>.svc.cluster.local:30000` (or
  `http://diffu-sglang-disagg.<namespace>.svc.cluster.local:30000` for the disaggregated head).
- The actors are clients, one page at a time each: as many actors as servers, or as denoisers **in all** (the
  front's own counts: `EXTRA_DENOISERS + 1`): `--gpus 1 --actors-per-gpu <that number>`. The run's workers need a
  GPU only for the read-back, about 2 GB an actor: one worker pod with one GPU is enough.

A page takes about a minute; `diffu-run` waits up to 1800 s for one, and any proxy, ingress or service mesh between
the run and the servers must allow as much. With `server.yaml`, a Service spreads connections, not requests, and
each actor keeps one connection: the actors need not land one on each replica.

**A run survives a server that is away.** When no connection opens, or the one a page was sent on drops before the
reply, the actor sends the page again every 5 s for up to 15 minutes (it says so in the run's log, and when the
page was answered); only then is the page a failed row. A page the server answers with an error (the HTTP 500 above)
is a failed row at once. Failed rows are drawn by running the same command again into the same `--out`
(INFERENCE.md, section 10).

## Verified, and not

Verified on one machine with one RTX PRO 6000 Blackwell, 3 Dec 2026, every page compared byte for byte with the
pages the same setting drew on the host on 1 Dec (scripts `runs/htr/sglang_image_gpu.sh` to
`sglang_image_gpu10.sh`, in the git history since 12 Dec; log `runs/htr/guide_check.log`):

- **The image**: built from the repository; one server in a container with the pod's hardening (the image's user, a
  read-only root, no capability): the same bytes, 75 s the first page and 60 s after.
- **`server.yaml`'s arguments**, read out of the file and run as a container: `/health` after 40 s, pages drawn, no
  sample or page kept, and the stop with a page in flight.
- **`disaggregated.yaml`'s two launchers**, read out of the file and run in two containers named and addressed as
  its pods (the pods' Kubernetes DNS names as the containers' network names): the front and one further denoiser
  started at once; all four roles registered by name after 35 s; pages drawn by both denoisers, the same bytes; the
  front alone (`EXTRA_DENOISERS` 0).
- **`diffu-run` (Ray Data) against those containers**, two actors: 6 pages, 3 a denoiser, none failed, the table's
  pages byte for byte the 1 Dec run's; and 4 pages with the front stopped and started again in the middle.
- **Every row of "When something stops".**
- **The launchers' logic** (a process dying, a stop): also with stand-in processes.

Not verified:

- Anything on a real cluster: the kubelet restarting a container in place (here a container that ended was removed
  and run again), the probes' timing, the cluster's own DNS (Docker's resolved the same names), a NetworkPolicy,
  the device plugin.
- More than three GPUs. (Two and three were measured after this list was written, each further denoiser on a GPU
  of its own, as containers on one workstation: 110 and 159 pages an hour against 58 on one, and 500 pages on two
  GPUs without a failed page. `docs/INFERENCE.md`, section 13, "More than one GPU, measured".)
- Mooncake between nodes (it ran between containers of one machine, over TCP).
- The Service's spread of the actors over `server.yaml`'s replicas.
- Host memory, CPUs and `/dev/shm` sizes (16 GiB was enough for one server and for the front).
- A denoiser pod asked to stop (SIGTERM) while it draws: the front's own denoiser, sent the same signal in the
  middle of a page, did not finish it.
