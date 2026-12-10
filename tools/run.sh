#!/bin/sh
# Run a Python script of this repo inside the vLLM image, with the GPU and the HF cache.
# usage: tools/run.sh /src/tools/check_ops.py [--bench]
. "$(dirname "$0")/env.sh"
exec docker run --rm --device /dev/kfd --device /dev/dri --group-add "$(getent group video | cut -d: -f3)" --group-add "$(getent group render | cut -d: -f3)" \
  --ipc=host -v "$HF_CACHE":/root/.cache/huggingface -v "$(cd "$(dirname "$0")/.." && pwd)":/src \
  -e HF_HUB_OFFLINE=1 --entrypoint python3 "$IMG" "$@"
