#!/usr/bin/env bash
# Build the reader page against packs at a URL and upload it to a static Hugging Face Space.
#   scripts/deploy_space.sh                      # defaults below
#   SPACE=user/space MODEL_BASE=https://…/onnx/ TOKENIZER_BASE=https://…/ scripts/deploy_space.sh
# MODEL_BASE is the folder that holds the packs (<MODEL_BASE><pack>/vision_encoder.onnx ...); TOKENIZER_BASE the
# folder with tokenizer.json and tokenizer_config.json. The defaults are this server's local routes (/packs/,
# /model/ of scripts/serve.mjs), which a Space cannot reach: give the URLs of a PUBLIC repository or bucket.
# The model repository Gabriel/diffu-nemotron-parse-htr (packs under onnx/) is private, and a browser cannot
# fetch from a private repository without a token, so a Space built against it would load nothing.
# The Space keeps whatever visibility it has; this only replaces its files.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
SPACE="${SPACE:?name the Space, e.g. SPACE=Gabriel/htr-reader-webgpu}"
MODEL_BASE="${MODEL_BASE:-/packs/}"
TOKENIZER_BASE="${TOKENIZER_BASE:-/model/}"
case "$MODEL_BASE$TOKENIZER_BASE" in
  *https://*) ;;
  *) echo "MODEL_BASE and TOKENIZER_BASE are local paths: a Space needs public https URLs." >&2; exit 1 ;;
esac
cd "$here"
VITE_MODEL_BASE="$MODEL_BASE" VITE_TOKENIZER_BASE="$TOKENIZER_BASE" bun run build
cp scripts/space_readme.md build/README.md
hf upload "$SPACE" build . --repo-type space --delete "*"
