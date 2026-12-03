# syntax=docker/dockerfile:1.11
#
# The SGLang image: an SGLang Diffusion server (sglang 0.5.23) that draws MOSS-Image pages from a sample page, with
# our plugin (packages/sglang_moss), SageAttention 2 built for the card, and Mooncake for the disaggregated layout.
# diffu-run's actors send it their pages (draw settings "engine": "sglang", --sglang-url); docs/INFERENCE.md,
# section 13, is the guide and deploy/sglang/ the manifests. No model weights: they are staged on a volume and
# mounted. The stages are section 13's "Setting up the SGLang environment", step for step. Build from the repo root:
#
#   docker buildx build -f .docker/sglang.dockerfile --platform linux/amd64 \
#     --build-arg BUILD_DATE=$(date -u +%FT%TZ) --build-arg VCS_REF=$(git rev-parse HEAD) \
#     --build-arg VERSION=$(git describe --always) -t <registry>/diffu-sglang:<tag> .
#
# One image a kind of card: SAGE_CUDA_ARCH is the architecture SageAttention's kernels are built for (12.0: the RTX
# PRO 6000 Blackwell, sm_120, the only one measured).
#
# The runtime keeps a CUDA compiler (nvcc 13.0 and g++), against the rule that a final image holds no build tools:
# SGLang compiles its own GPU kernels the first time they are used (for MOSS-Image with the plugin: two by nvcc, the
# fused modulate-scale-shift and residual-gate-add, and the rest by Triton) and keys their cache by the compilers'
# versions, so a server without them cannot draw. The cache is ~/.cache (HOME is /tmp): under a read-only root, /tmp
# must be mounted executable (a Kubernetes emptyDir is; `docker run --tmpfs /tmp:exec`). A container starts with it
# empty, so the first page of every new container compiles them (docs/INFERENCE.md, section 13, "One server on one
# GPU", has the seconds).
#
# torch comes from the cu130 index; its CUDA libraries are pip packages in the venv. The host needs an NVIDIA driver
# for CUDA 13 (580 or newer).

# ── uv: the uv binary (0.12.18, by digest), copied into the builder only ────────────────────────────────────────
FROM ghcr.io/astral-sh/uv:0.12.18@sha256:3adc3706091ce7c2fe595e669628caedd6d951551b92b258b7e7dbe06d9440bc AS uv

# ── base: Ubuntu 24.04 (by digest), what the runtime loads, and the CUDA 13.0 compiler SGLang's kernel JIT calls ──
FROM ubuntu:24.04@sha256:168a88cc61bdd95c8f871e3903d4e0a525e340c2b28a70dadd6d1503ecc7c391 AS base
SHELL ["/bin/bash", "-eo", "pipefail", "-c"]
# NVIDIA's apt repository, by its keyring package (checksum-pinned)
ADD --checksum=sha256:d2a6b11c096396d868758b86dab1823b25e14d70333f1dfa74da5ddaf6a06dba \
    https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb \
    /tmp/cuda-keyring.deb
# OpenMP, CA roots, tini; what Mooncake's engine loads (curl, ibverbs with its providers, numa); nvcc 13.0.88 with the
# headers the kernels read (cudart-dev, crt, cccl: the versions the measurements compiled with) and, as its
# dependency, g++ (build-essential).
# Reason: the digest-pinned base fixes the release; apt resolves that release's current security updates.
# hadolint ignore=DL3008
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && dpkg -i /tmp/cuda-keyring.deb && rm /tmp/cuda-keyring.deb \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        libgomp1 tini \
        libcurl4t64 libibverbs1 ibverbs-providers libnuma1 \
        cuda-nvcc-13-0=13.0.88-1 cuda-crt-13-0=13.0.88-1 cuda-cudart-dev-13-0=13.0.96-1 cuda-cccl-13-0=13.0.85-1 \
    && rm -rf /var/lib/apt/lists/*
ENV CUDA_HOME=/usr/local/cuda-13.0 \
    PATH="/usr/local/cuda-13.0/bin:${PATH}"

# ── sageattention: SageAttention 2's source at the commit that was measured ─────────────────────────────────────
FROM scratch AS sageattention
ADD https://github.com/thu-ml/SageAttention.git#d9704247a5139ab4c03bf7fc6b35cc0e2cbb5ea4 /SageAttention

# ── builder: a managed Python 3.12 and the SGLang environment in /opt/venv ──────────────────────────────────────
FROM base AS builder
ARG SAGE_CUDA_ARCH=12.0
ARG MAX_JOBS=8
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PYTHON_PREFERENCE=only-managed \
    UV_PYTHON_DOWNLOADS=auto
WORKDIR /src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv python install 3.12 \
    && uv venv --python 3.12 /opt/venv
# 1. SGLang and torch: the packages the measurements ran on, each at its version. sglang 0.5.23 asks for a beta of
# flash-attn-4, hence --prerelease=allow (the list is pinned, so the option changes nothing in it); `kernels`, which
# downloads compute kernels from the Hub at run time and MOSS-Image never uses, is left out.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=packages/sglang_moss/requirements-sglang-0.5.23-cu130.txt,target=requirements.txt \
    printf 'kernels ; sys_platform == "never"\n' > /tmp/overrides.txt \
    && uv pip install --python /opt/venv/bin/python -r requirements.txt \
        --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match \
        --prerelease=allow --overrides /tmp/overrides.txt
# 2. SageAttention 2, built for the card. torch 2.14's headers need C++20; its setup.py asks for C++17. torch's
# headers also read cuSPARSE's, cuBLAS's and cuSOLVER's, which the base's compiler packages do not hold (a whole CUDA
# toolkit would): CUDA_INC_PATH, which torch's extension builder adds to the include path, names the copies that
# torch's own pip packages carry in the venv, so the build needs no further system package.
COPY --from=sageattention /SageAttention /src/SageAttention
RUN --mount=type=cache,target=/root/.cache/uv \
    sed -i 's/-std=c++17/-std=c++20/g' /src/SageAttention/setup.py \
    && uv pip install --python /opt/venv/bin/python ninja setuptools wheel \
    && TORCH_CUDA_ARCH_LIST="${SAGE_CUDA_ARCH}" MAX_JOBS="${MAX_JOBS}" CUDA_VISIBLE_DEVICES="" \
        CUDA_INC_PATH=/opt/venv/lib/python3.12/site-packages/nvidia/cu13/include \
        uv pip install --python /opt/venv/bin/python --no-build-isolation /src/SageAttention
# 3. Mooncake, which passes tensors between the roles of a disaggregated server (the wheel built for CUDA 13)
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --python /opt/venv/bin/python mooncake-transfer-engine-cuda13==0.3.14
# 4. our plugin, as a wheel's files in a folder of its own (no source tree in the image), not in /opt/venv: the
# runtime copies it as a layer of its own, so a change to the plugin builds and pushes kilobytes, and the layer of
# the environment (11 GB) stays the one already built and pushed
COPY packages/sglang_moss/pyproject.toml packages/sglang_moss/README.md packages/sglang_moss/
COPY packages/sglang_moss/src packages/sglang_moss/src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --python /opt/venv/bin/python --no-deps --target /opt/plugin ./packages/sglang_moss
# 5. the check of the guide, from a folder that is not the SageAttention checkout: torch, SageAttention and the
# plugin import without a GPU. Mooncake's engine cannot be imported here: it links the NVIDIA driver's own library
# (libcuda.so.1), which the NVIDIA container runtime mounts when a container starts on a GPU host. Of the libraries
# the engine loads, that one alone may be missing in the image.
WORKDIR /tmp
RUN CUDA_VISIBLE_DEVICES="" PYTHONPATH=/opt/plugin /opt/venv/bin/python -c "import torch, sageattention, diffu_sglang_moss; print('ok', torch.__version__)" \
    && missing="$(ldd /opt/venv/lib/python3.12/site-packages/mooncake/engine.so | awk '/not found/ {print $1}' | sort -u | tr '\n' ' ')" \
    && echo "Mooncake's engine does not find: ${missing}" \
    && [ "${missing}" = "libcuda.so.1 " ]

# ── runtime: the Python and the venv on the base, a non-root user ───────────────────────────────────────────────
FROM base AS runtime
ARG BUILD_DATE
ARG VCS_REF
ARG VERSION
LABEL org.opencontainers.image.created="${BUILD_DATE}" \
      org.opencontainers.image.revision="${VCS_REF}" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.title="diffu-sglang" \
      org.opencontainers.image.description="SGLang Diffusion serving MOSS-Image from a sample page (diffu_sglang_moss, SageAttention 2), for diffu-run" \
      org.opencontainers.image.licenses="Apache-2.0"
COPY --link --from=builder /opt/python /opt/python
COPY --link --from=builder /opt/venv /opt/venv
# the plugin into the environment's packages, as a layer of its own (builder, step 4)
COPY --link --from=builder /opt/plugin/ /opt/venv/lib/python3.12/site-packages/
RUN groupadd -r --gid 10001 diffu \
    && useradd -r --no-create-home --shell /usr/sbin/nologin --uid 10001 --gid 10001 diffu \
    && { find / -xdev -perm /6000 -type f -exec chmod a-s {} + || true; }
# HOME and every cache under /tmp; the model folder is read from a mounted volume and never fetched (HF_HUB_OFFLINE);
# the plugin is loaded by every SGLang process; Mooncake over TCP (as verified; unset both on an RDMA network);
# 8 threads a process, as the measured runs
ENV PATH="/opt/venv/bin:${PATH}" \
    HOME=/tmp \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    DO_NOT_TRACK=1 \
    SGLANG_EXTERNAL_MODEL_PACKAGE=diffu_sglang_moss \
    MC_FORCE_TCP=1 \
    MOONCAKE_PROTOCOL=tcp \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    OMP_NUM_THREADS=8
USER 10001:10001
WORKDIR /tmp
ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["sglang", "serve", "--model-type", "diffusion", "--help"]
