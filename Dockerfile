# vLLM ROCm image with the kosken_rdna4 kernels and vLLM plugin, for gfx1201 (RDNA4).
# docker build -t ghcr.io/koskenai/vllm-openai-rocm-rdna4:v0.36.0rc1.post5007 .
# Base: the vLLM ROCm nightly of 2026-12-19 (vLLM 0.36.0rc1.dev409, commit 9192bb2). It has Inkling 2 Mini
# on RDNA4 (vllm-project/vllm#70848) and the QSA early exit (#73048). patches/qsa-rdna4-tiles.diff adds the
# RDNA4 QSA launch profile of #72068, still open upstream.
ARG BASE=vllm/vllm-openai-rocm:nightly-rocm101-9192bb291ca9f67c264152a46458a9dbf97daf48
FROM ${BASE}
COPY patches/qsa-rdna4-tiles.diff /tmp/qsa-rdna4-tiles.diff
RUN patch -p1 -d / < /tmp/qsa-rdna4-tiles.diff && rm /tmp/qsa-rdna4-tiles.diff \
 && python3 -m py_compile /usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/amd/ops/qsa.py
LABEL org.opencontainers.image.source="https://github.com/koskenai/kosken-rdna4-hip" \
      org.opencontainers.image.description="vLLM ROCm with the kosken-rdna4 HIP kernels for Qwen4-35B-A3B on RDNA4 (gfx1201); runs Inkling 2 Mini too. Experimental." \
      org.opencontainers.image.licenses="MIT"
COPY pyproject.toml LICENSE README.md /opt/kosken-rdna4/
COPY csrc /opt/kosken-rdna4/csrc
COPY kosken_rdna4 /opt/kosken-rdna4/kosken_rdna4
RUN cd /opt/kosken-rdna4 \
 && PYTORCH_ROCM_ARCH=gfx1201 MAX_JOBS=8 python3 -c "from torch.utils.cpp_extension import load; load(name='kosken_rdna4_C', sources=['csrc/kosken_rdna4.cu'], extra_cuda_cflags=['-O3', '--offload-arch=gfx1201'], build_directory='/tmp/kbuild', is_python_module=False)" \
 && cp /tmp/kbuild/kosken_rdna4_C.so kosken_rdna4/_C.so && rm -rf /tmp/kbuild \
 && pip install --no-deps --no-build-isolation . \
 && python3 -c "import importlib.metadata as m; assert any(e.value.startswith('kosken_rdna4') for e in m.entry_points(group='vllm.general_plugins'))"
ENV KOSKEN_HIP_MOE=1 KOSKEN_HIP_HC=1 KOSKEN_DRAFT_VOCAB=0
