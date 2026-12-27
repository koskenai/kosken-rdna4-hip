# vLLM ROCm image with the kosken_rdna4 kernels and vLLM plugin, for gfx1201 (RDNA4).
# docker build -t ghcr.io/koskenai/vllm-openai-rocm-rdna4:v0.36.0rc1.post5008 .
# Base: the vLLM ROCm nightly of 2026-12-26 (vLLM 0.36.0rc1.dev879, commit 20a55df). It has Inkling 2 Mini
# on RDNA4 (vllm-project/vllm#70848) and the QSA early exit (#73048). patches/qsa-rdna4-tiles.diff adds the
# RDNA4 QSA launch profile of #72068, still open upstream. patches/mellum-native.diff adds a native Mellum
# model and its MTP draft (vLLM serves Mellum through the Transformers backend, with an uncompiled MTP).
ARG BASE=vllm/vllm-openai-rocm:nightly-rocm101-20a55dfe0f4bf30a7a519990d9515922264f5772
FROM ${BASE}
COPY patches/qsa-rdna4-tiles.diff /tmp/qsa-rdna4-tiles.diff
RUN patch -p1 -d / < /tmp/qsa-rdna4-tiles.diff && rm /tmp/qsa-rdna4-tiles.diff \
 && python3 -m py_compile /usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/amd/ops/qsa.py
COPY patches/mellum-native.diff /tmp/mellum-native.diff
RUN patch -p1 -d /usr/local/lib/python3.14/dist-packages < /tmp/mellum-native.diff && rm /tmp/mellum-native.diff \
 && cd /usr/local/lib/python3.14/dist-packages/vllm && python3 -m py_compile model_executor/models/mellum.py \
    model_executor/models/mellum_mtp.py model_executor/models/registry.py config/speculative.py
LABEL org.opencontainers.image.source="https://github.com/koskenai/kosken-rdna4-hip" \
      org.opencontainers.image.description="vLLM ROCm with the kosken-rdna4 HIP kernels for Qwen4-35B-A3B on RDNA4 (gfx1201); runs Inkling 2 Mini and native Mellum too. Experimental." \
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
