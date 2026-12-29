# kosken-rdna4-hip

HIP decode kernels for [`BarraHome/Qwen4-35B-A3B-W4A16-Kosken`](https://huggingface.co/BarraHome/Qwen4-35B-A3B-W4A16-Kosken) on vLLM ROCm, for AMD RDNA4 (gfx1201, tested on a Radeon AI PRO R9700).

The kernels replace two parts of each decode step:

- the MoE block (router, top 8, int4 experts, shared expert) in 4 kernel launches instead of about 16;
- the hyper-connection mix in 3 launches instead of 5 to 7.

Every sum has a fixed order, so the output is deterministic. vLLM is not rebuilt: a vLLM plugin routes the work to the kernels at decode sizes and keeps the stock code for prefill.

## Results

One R9700, MTP with 4 speculative tokens, `tools/spec_bench.py` (5 prompts, 512 output tokens, decode tokens per second):

| | chat | greedy |
|---|---|---|
| vLLM ROCm `v0.35.0.post5002` | 82.4 | 84.7 |
| with these kernels | 164.3 | 171.5 |

Mean NLL on about 25k tokens of text and code: 1.0448 stock, 1.0462 with the kernels. Two runs of the same code differ by up to 0.003.

## Use

The image is on GHCR: `ghcr.io/koskenai/vllm-openai-rocm-rdna4:v0.36.0rc1.post5013` (it adds MiniCPM5-15B-A2.5B; the tag `experimental` still points to post5008). To build it yourself: `docker build -t ghcr.io/koskenai/vllm-openai-rocm-rdna4:v0.36.0rc1.post5013 .`

post5013 is built on the vLLM ROCm nightly of 2026-12-26 (vLLM 0.36.0rc1.dev879, commit 20a55df) plus three patches: `patches/qsa-rdna4-tiles.diff` (the RDNA4 QSA launch profile of vllm-project/vllm#72068) and `patches/mellum-native.diff` (a native Mellum model and its MTP draft, see below), and `patches/minicpm5.diff` (MiniCPM5 on AMD, see below). The base is a nightly and not the `v0.36.0` release because the release was cut from main on 2026-12-15 and lacks the QSA early exit (vllm-project/vllm#73048). The earlier `v0.36.0rc1.post5012`, `v0.36.0rc1.post5008`, `v0.36.0rc1.post5007` and `v0.35.0.post5005` stay on GHCR.

```sh
docker run --device /dev/kfd --device /dev/dri --ipc=host \
  -v ~/.cache/huggingface:/root/.cache/huggingface -p 8000:8000 \
  ghcr.io/koskenai/vllm-openai-rocm-rdna4:v0.36.0rc1.post5013 \
  vllm serve BarraHome/Qwen4-35B-A3B-W4A16-Kosken --trust-remote-code \
  --speculative-config '{"method":"mtp","num_speculative_tokens":4}'
```

### Mellum

The MoE kernels also run `BarraHome/Mellum2.1-12B-A2.5B-Thinking-W4A16-Kosken` (hidden 2304, expert intermediate 896, 64 experts, top-8, no shared expert, int4 groups of 128). For this shape the experts run on the matrix cores (WMMA): each active expert's weights are read once for all the tokens routed to it, so the cost follows the number of distinct experts, not tokens times top-k. The log line is `kosken_rdna4: HIP MoE on for Mellum`; `KOSKEN_HIP_MOE_MELLUM=0` keeps the stock path.

One MoE layer on the R9700 (`tools/check_ops.py --mellum --bench`, layer 0), HIP vs vLLM's stock Triton WNA16 path, in microseconds:

| M | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| HIP | 47 | 71 | 131 | 223 | 314 | 364 | 402 |
| vLLM stock | 144 | 196 | 285 | 421 | 592 | 737 | 993 |

Served with `--speculative-config '{"method":"mtp","num_speculative_tokens":1}' --gpu-memory-utilization 0.9 --max-model-len 131072 --enable-chunked-prefill --enable-prefix-caching`, `vllm bench serve` on ShareGPT through the chat API (output up to 1536 tokens), output tokens per second per user:

| Concurrent users | 1 | 4 | 8 |
|---|---|---|---|
| Thinking, stock | 103.6 | 77.4 | 71.9 |
| Thinking, HIP | 142.8 | 106.3 | 89.3 |
| No thinking, stock | 100.8 | 79.0 | 70.1 |
| No thinking, HIP | 141.3 | 108.0 | 90.4 |

Stock vLLM serves Mellum through the Transformers modeling backend, and that backend runs the MTP draft layer uncompiled: about 110 small kernels per decode step. post5008 adds a native vLLM Mellum model (`patches/mellum-native.diff`, from the `mellum-native` branch of bet0x/vllm): it reuses the Qwen3-MoE attention and MoE block with a sliding window and a rotary embedding per layer type, and compiles the MTP draft. The HIP MoE kernels run in the native model too (log line `kosken_rdna4: Mellum MoE (native) blocks on the HIP path`).

Same flags as above, 8 prompts with 512 greedy output tokens each, output tokens per second:

| | 1 user | 4 users (total) |
|---|---|---|
| post5007 (Transformers backend, HIP MoE) | 147.5 | 440.2 |
| post5008 (native model, HIP MoE) | 163.3 | 474.2 |

MTP acceptance stays the same (1.7 to 1.8). Against an fp32 reference built from the checkpoint, both paths have the same per-token logprob error. With 2 speculative tokens the speed is the same; with 3 it is lower.

### MiniCPM5

From post5012, the MoE kernels also run [`BarraHome/MiniCPM5-15B-A2.5B-W4A16-Kosken`](https://huggingface.co/BarraHome/MiniCPM5-15B-A2.5B-W4A16-Kosken): 160 experts, top 16, sigmoid routing with a bias, a routed scale and an int8 shared expert.

```sh
docker run --device /dev/kfd --device /dev/dri --ipc=host \
  -v ~/.cache/huggingface:/root/.cache/huggingface -p 8000:8000 \
  ghcr.io/koskenai/vllm-openai-rocm-rdna4:v0.36.0rc1.post5013 \
  vllm serve BarraHome/MiniCPM5-15B-A2.5B-W4A16-Kosken --max-model-len 131072 \
  --enable-auto-tool-choice --tool-call-parser minicpm5 --reasoning-parser qwen3 \
  --speculative-config '{"method":"dspark","model":"openbmb/MiniCPM5-15B-A2.5B-DSpark","num_speculative_tokens":2}'
```

From post5013, the routed experts run on the matrix cores: each active expert's weights are read once for all the tokens routed to it. Chat benchmark on the R9700, DSpark with 2 tokens, total output tokens per second:

| Users | post5012 | post5013 |
|---|---|---|
| 1 | 200 | 212 |
| 4 | 381 | 515 |
| 8 | 464 | 755 |
| 16 | 527 | 1060 |

With the stock MoE and the same patches, one user gets 86 to 90 tok/s.

Keep the default draft mode. `"draft_sample_method":"probabilistic"` raised the acceptance to about 65%, but a step took 19 ms instead of 10 ms with one user.

`tools/check_minicpm5.py` compares the MoE op with an fp32 reference on real weights. The matrix-core path was checked on layer 1 for 1 to 64 tokens: its error is the same as the error of a reference with the stock BF16 rounding. On the full model, 3,000 greedy tokens scored again with the stock kernels have the same first choice in 97.4% of the positions.

`patches/minicpm5.diff` has three changes:

- `topk` is a constant in `grouped_topk` (vllm-project/vllm#76953). Without it, the Triton compiler for AMD hangs at the start with 160 experts.
- `torch.compile` covers the MiniCPM5 model.
- compressed-tensors keeps its CUDA-only Triton kernels off ROCm (vllm-project/compressed-tensors#991), so a quantization run does not need `CT_ENFORCE_EAGER=1`.

### Inkling 2 Mini

The nightly base runs `thinkingmachines/Inkling-2-Mini` (NVFP4 experts as W4A16 on RDNA4, vllm-project/vllm#70848). The kernels of this repo do not touch it. On one R9700 (32 GB) it needs `--max-num-seqs 16` (the sampler warmup over the 200k vocabulary runs out of memory at the default 256) and fits about 44k tokens of KV cache, so `--max-model-len 32768`; the KV cache must stay BF16 (`--kv-cache-dtype fp8` is refused for Inkling2).

```sh
vllm serve thinkingmachines/Inkling-2-Mini --max-model-len 32768 --max-num-seqs 16 \
  --reasoning-parser inkling \
  --speculative-config '{"method":"dspark","num_speculative_tokens":3,"draft_sample_method":"probabilistic"}'
```

Measured 2026-12-19, one user, five prompts of up to 512 tokens: 60.7 tok/s mean (45 to 83), dspark acceptance 44% (1,429 of 3,255 draft tokens). Images work through the same endpoint.

The vLLM log shows `kosken_rdna4: HIP MoE on` and `kosken_rdna4: HIP hyper-connection mix running` when the kernels run.

Switches (environment variables):

| Variable | Image default | Effect |
|---|---|---|
| `KOSKEN_HIP_MOE` | 1 | fused MoE kernels |
| `KOSKEN_HIP_MOE_MELLUM` | same as `KOSKEN_HIP_MOE` | fused MoE kernels for Mellum |
| `KOSKEN_HIP_MOE_MINICPM5` | same as `KOSKEN_HIP_MOE` | fused MoE kernels for MiniCPM5 |
| `KOSKEN_MOE_MMA_MIN_M` | 1 | MiniCPM5: smallest token count for the matrix-core path; below it the plain kernels run |
| `KOSKEN_HIP_HC` | 1 | fused hyper-connection kernels |
| `KOSKEN_MOE_MAX_M` | 64 | largest token count for the MoE kernels (64 is the kernel limit) |
| `KOSKEN_MELLUM_MAX_M` | 64 | largest token count for the Mellum MoE kernels (64 is the kernel limit) |
| `KOSKEN_HC_MAX_M` | 16 | largest token count for the hyper-connection kernels |
| `KOSKEN_DRAFT_VOCAB` | 0 | MTP draft logits on the first K token ids only. Off: at K=65536 on the R9700 (256K, KV 4.05 GiB) spec_bench greedy goes 172.8 -> 189.5 tok/s but chat sampling 162.0 -> 152.5, and adding the special-token rows [248044, 248320) like Loom does leaves acceptance the same (2.08 chat, 2.19 greedy) and chat slower (102.4) |

With every switch at 0 the image behaves like the base image.

## Develop

The tools run in the base vLLM image with Docker. Set `HF_CACHE` to the directory or Docker volume that holds the model (default `~/.cache/huggingface`).

```sh
tools/build.sh                               # build kosken_rdna4/_C.so
tools/run.sh /src/tools/check_ops.py --bench # compare each op with an fp32 and a stock-rounding reference on real weights
tools/run.sh /src/tools/kprof.py 1 5 16      # per-kernel GPU time at these token counts
tools/resource.sh                            # VGPRs, scratch and spills per kernel
```

`tools/spec_bench.py PORT MODEL` and `tools/nll_eval.py PORT MODEL TEXTS_DIR` measure a running server.

## Limits

- Built for the shapes of these models: hidden 2048 with expert intermediate 512 (Qwen4, MiniCPM5) and hidden 2304 with 896 (Mellum), up to 256 experts and top 16; 4 hyper-connection streams with rank 256.
- One GPU: no tensor, expert or sequence parallel.
- gfx1201 only.

## License

MIT
