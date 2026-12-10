#!/bin/sh
# Print VGPRs, scratch and spills of each kernel. Run tools/build.sh first.
cd "$(dirname "$0")/.."
. tools/env.sh
docker run --rm -v "$PWD":/src --entrypoint sh "$IMG" -c '
flags=$(sed -n "s/^cuda_cflags = //p" /src/build/build.ninja)
$HIP_PATH/bin/hipcc $flags -O3 --offload-arch=gfx1201 --cuda-device-only -c /src/csrc/kosken_rdna4.hip -o /tmp/x.o -Rpass-analysis=kernel-resource-usage 2>&1 | grep -E "Function Name|VGPRs:|ScratchSize|Occupancy|VGPRs Spill" | sed "s/.*remark: //"'
