#!/bin/sh
# Build kosken_rdna4/_C.so inside the vLLM image (its torch and ROCm SDK).
# KDEFS passes extra compiler flags, for example KDEFS="-DRTILE=4 -DWPT=8".
set -e
cd "$(dirname "$0")/.."
. tools/env.sh
mkdir -p build
docker run --rm -v "$PWD":/src -e KDEFS="$KDEFS" -e PYTORCH_ROCM_ARCH=gfx1201 -e MAX_JOBS=8 --entrypoint python3 "$IMG" -c "
import os
from torch.utils.cpp_extension import load
load(name='kosken_rdna4_C', sources=['/src/csrc/kosken_rdna4.cu'], extra_cuda_cflags=['-O3', '--offload-arch=gfx1201'] + os.environ.get('KDEFS', '').split(), build_directory='/src/build', verbose=False, is_python_module=False)
"
cp build/kosken_rdna4_C.so kosken_rdna4/_C.so
docker run --rm -v "$PWD":/src --entrypoint chown "$IMG" -R "$(id -u):$(id -g)" /src/build /src/kosken_rdna4 /src/csrc
echo built kosken_rdna4/_C.so
