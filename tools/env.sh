# Shared settings of the tools. Override any of them in the environment.
IMG=${IMG:-vllm/vllm-openai-rocm:v0.35.0.post5002}  # base vLLM ROCm image (torch + ROCm SDK)
HF_CACHE=${HF_CACHE:-$HOME/.cache/huggingface}        # holds BarraHome/Qwen4-35B-A3B-W4A16-Kosken
