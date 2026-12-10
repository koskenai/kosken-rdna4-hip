# vLLM ROCm image with the kosken_rdna4 kernels and vLLM plugin, for gfx1201 (RDNA4).
# docker build -t vllm-openai-rocm-kosken-rdna4 .
ARG BASE=vllm/vllm-openai-rocm:v0.35.0.post5002
FROM ${BASE}
LABEL org.opencontainers.image.source="https://github.com/koskenai/kosken-rdna4-hip" \
      org.opencontainers.image.description="vLLM ROCm with the kosken-rdna4 HIP kernels for Qwen4-35B-A3B on RDNA4 (gfx1201). Experimental." \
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
