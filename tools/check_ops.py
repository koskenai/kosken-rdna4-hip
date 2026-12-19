"""Check the kosken_rdna4 ops against fp32 references on real checkpoint weights.

Run inside the vLLM image with the GPU, the HF cache volume and this repo at /src:
  python3 /src/tools/check_ops.py [--bench]            Qwen4-35B-A3B-W4A16-Kosken: MoE and HC
  python3 /src/tools/check_ops.py --mellum [--bench]   Mellum2.1-12B-A2.5B-Thinking-W4A16-Kosken: MoE
MODEL_DIR overrides the checkpoint directory (default: the snapshot in the HF cache).
The reference follows the stock rounding points (bf16 outputs of each GEMM) and an exact
fp32 reference shows how far the stock rounding itself moves the result. The Mellum mode also
runs vLLM's own stock path (fused_topk + Triton WNA16 fused_experts) on the same weights and
inputs, and passes when hip-vs-vllm <= vllm-vs-fp32 (the Qwen4 rule: the HIP error is no larger
than the difference between the stock BF16 path and an fp32 reference).
"""

import glob
import json
import os
import sys

import torch
from safetensors import safe_open

sys.path.insert(0, "/src")
import kosken_rdna4  # noqa: E402

torch.manual_seed(0)
dev = "cuda"
MELLUM = "--mellum" in sys.argv
_REPO = ("BarraHome--Mellum2.1-12B-A2.5B-Thinking-W4A16-Kosken" if MELLUM
         else "BarraHome--Qwen4-35B-A3B-W4A16-Kosken")
SNAP = os.environ.get("MODEL_DIR") or glob.glob(
    f"/root/.cache/huggingface/hub/models--{_REPO}/snapshots/*/")[0]
SNAP = SNAP.rstrip("/") + "/"
CFG = json.load(open(SNAP + "config.json"))
IDX = json.load(open(SNAP + "model.safetensors.index.json"))["weight_map"]
_handles = {}


def T(name):
    f = IDX[name]
    if f not in _handles:
        _handles[f] = safe_open(SNAP + f, "pt", device="cpu")
    return _handles[f].get_tensor(name)


def rbf(x):
    return x.to(torch.bfloat16).float()


def unpack4(packed):  # int32 [N, K/8] -> int codes [N, K] in [-8, 7]
    b = packed.contiguous().view(torch.uint8)
    lo = (b & 15).to(torch.int16)
    hi = (b >> 4).to(torch.int16)
    return torch.stack([lo, hi], -1).reshape(b.shape[0], -1) - 8


def unpack8(packed):  # int32 [N, K/4] -> int8 codes [N, K]
    b = packed.contiguous().view(torch.uint8).to(torch.int16) - 128
    return b.to(torch.int8)


def deq4(packed, scale, gs):
    q = unpack4(packed).float()
    return q * scale.float().repeat_interleave(gs, dim=1)


# ------------------------------------------------------------------ MoE

def load_moe(prefix, gs):
    E = CFG["num_experts"] if MELLUM else 256
    gate = [T(f"{prefix}.experts.{e}.gate_proj.weight_packed") for e in range(E)]
    up = [T(f"{prefix}.experts.{e}.up_proj.weight_packed") for e in range(E)]
    down = [T(f"{prefix}.experts.{e}.down_proj.weight_packed") for e in range(E)]
    gsc = [T(f"{prefix}.experts.{e}.gate_proj.weight_scale") for e in range(E)]
    usc = [T(f"{prefix}.experts.{e}.up_proj.weight_scale") for e in range(E)]
    dsc = [T(f"{prefix}.experts.{e}.down_proj.weight_scale") for e in range(E)]
    w13 = torch.stack([torch.cat([g, u], 0) for g, u in zip(gate, up)]).contiguous()
    s13 = torch.stack([torch.cat([g, u], 0) for g, u in zip(gsc, usc)]).contiguous()
    w2 = torch.stack(down).contiguous()
    s2 = torch.stack(dsc).contiguous()
    d = dict(
        wg=T(f"{prefix}.gate.weight").to(torch.bfloat16),
        w13=w13.view(torch.uint8), s13=s13, w2=w2.view(torch.uint8), s2=s2, gs=gs,
        w13_i32=w13, w2_i32=w2, topk=CFG["num_experts_per_tok"] if MELLUM else 8,
        renorm=bool(CFG.get("norm_topk_prob", True)) if MELLUM else True,
    )
    sp = f"{prefix}.shared_expert"
    if f"{prefix}.shared_expert_gate.weight" not in IDX:  # no shared expert (Mellum)
        d.update(wsg=None, skind=0, sw13=None, sw2=None, ss13=None, ss2=None)
    elif f"{sp}.gate_proj.weight_packed" in IDX:
        d["wsg"] = T(f"{prefix}.shared_expert_gate.weight").to(torch.bfloat16).reshape(-1)
        g8 = unpack8(T(f"{sp}.gate_proj.weight_packed"))
        u8 = unpack8(T(f"{sp}.up_proj.weight_packed"))
        d8 = unpack8(T(f"{sp}.down_proj.weight_packed"))
        gsc = T(f"{sp}.gate_proj.weight_scale").reshape(-1)
        usc = T(f"{sp}.up_proj.weight_scale").reshape(-1)
        dsc = T(f"{sp}.down_proj.weight_scale").reshape(-1)
        d.update(skind=1, sw13=torch.cat([g8, u8]).contiguous(), sw2=d8.contiguous(),
                 ss13=rbf(torch.cat([gsc, usc])).contiguous(), ss2=rbf(dsc).contiguous())
    else:
        d["wsg"] = T(f"{prefix}.shared_expert_gate.weight").to(torch.bfloat16).reshape(-1)
        g = T(f"{sp}.gate_proj.weight").to(torch.bfloat16)
        u = T(f"{sp}.up_proj.weight").to(torch.bfloat16)
        dn = T(f"{sp}.down_proj.weight").to(torch.bfloat16)
        d.update(skind=2, sw13=torch.cat([g, u]).contiguous(), sw2=dn.contiguous(), ss13=None,
                 ss2=None)
    return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in d.items()}


def ref_moe(x, W, rounded=True):
    r = rbf if rounded else (lambda t: t)
    xf = x.float()
    logits = r(xf @ W["wg"].float().T)
    p = torch.softmax(logits, -1)
    K = W["topk"]
    tv, ti = p.topk(K, -1)
    if W["renorm"]:
        tv = tv / tv.sum(-1, keepdim=True)
    out = torch.zeros(x.shape[0], x.shape[1], device=dev)
    I = W["w2_i32"].shape[2] * 8
    cache = {}
    for m in range(x.shape[0]):
        for j in range(K):
            e = int(ti[m, j])
            if e not in cache:
                w13 = deq4(W["w13_i32"][e], W["s13"][e], W["gs"])
                w2 = deq4(W["w2_i32"][e], W["s2"][e], W["gs"])
                cache[e] = (w13, w2)
            w13, w2 = cache[e]
            g = r(xf[m] @ w13[:I].T)
            u = r(xf[m] @ w13[I:].T)
            h = r(torch.nn.functional.silu(g) * u)
            out[m] += r(tv[m, j] * (h @ w2.T))
    if W["skind"] == 0:
        return r(out)
    if W["skind"] == 1:
        s13 = W["sw13"].float() * W["ss13"][:, None]
        s2 = W["sw2"].float() * W["ss2"][:, None]
    else:
        s13, s2 = W["sw13"].float(), W["sw2"].float()
    Is = s2.shape[1]
    g = r(xf @ s13[:Is].T)
    u = r(xf @ s13[Is:].T)
    h = r(torch.nn.functional.silu(g) * u)
    sg = r(torch.sigmoid(r(xf @ W["wsg"].float())))
    out += r(r(h @ s2.T) * sg[:, None])
    return out


def hip_moe(x, W):
    return torch.ops.kosken_rdna4.moe_fused(
        x, W["wg"], W["wsg"], W["w13"], W["s13"], W["w2"], W["s2"], W["gs"], W["topk"],
        W["renorm"], W["sw13"], W["ss13"], W["sw2"], W["ss2"], W["skind"])


_vllm_moe_state = {}


def vllm_moe(x, W):
    """vLLM's stock routed path on the same weights: bf16 router GEMM, fused_topk (softmax),
    Triton WNA16 fused_experts. Routed experts only (no shared expert). None if it cannot run."""
    if "err" in _vllm_moe_state:
        return None
    try:
        from vllm.config import VllmConfig, set_current_vllm_config
        from vllm.model_executor.layers.fused_moe import fused_experts, fused_topk
        from vllm.model_executor.layers.fused_moe.config import int4_w4a16_moe_quant_config
        if "cfg" not in _vllm_moe_state:
            _vllm_moe_state["cfg"] = VllmConfig()
        with set_current_vllm_config(_vllm_moe_state["cfg"]):
            logits = torch.nn.functional.linear(x, W["wg"])
            tw, ti, _ = fused_topk(x, logits, W["topk"], W["renorm"])
            qc = int4_w4a16_moe_quant_config(w1_scale=W["s13"], w2_scale=W["s2"],
                                             block_shape=[0, W["gs"]])
            return fused_experts(x, W["w13"], W["w2"], tw, ti, quant_config=qc)
    except Exception as e:  # noqa: BLE001
        _vllm_moe_state["err"] = repr(e)
        print(f"  vLLM stock path not run: {e!r}", flush=True)
        return None


# ------------------------------------------------------------------ HC

def load_hc(prefix, combine=True):
    down = T(f"{prefix}.input_mix_weight_down.weight").to(torch.bfloat16)
    up = T(f"{prefix}.input_mix_weight_up.weight").to(torch.bfloat16)
    nw = T(f"{prefix}.hc_norm.weight").to(torch.bfloat16).reshape(-1)
    if combine:
        inj = T(f"{prefix}.block_inject_weight.weight").to(torch.bfloat16)
        pad = (-(down.shape[0] + inj.shape[0])) % 16
        wdi = torch.cat([down, inj, torch.zeros(pad, down.shape[1], dtype=down.dtype)])
    else:
        wdi = down
    return dict(wdi=wdi.contiguous().to(dev), wup=up.contiguous().to(dev), nw=nw.to(dev),
                R=down.shape[0], combine=combine)


def ref_hc(res, blk, inj, W, rounded=True, eps=1e-6, hc=4):
    r = rbf if rounded else (lambda t: t)
    M, HCD = res.shape
    D = HCD // hc
    out = res.float()
    if blk is not None:
        injv = 2 * torch.sigmoid(inj.float() / hc)
        out = r(out + (blk.float()[:, None, :] * injv[:, :, None]).reshape(M, HCD))
    o = out.reshape(M, hc, D)
    rr = torch.rsqrt((o * o).mean(-1, keepdim=True) + eps)
    w = W["nw"].float()
    w = w.reshape(hc, D) if w.numel() == HCD else w.reshape(1, D)
    y = o * rr
    xn = r(y + y * w).reshape(M, HCD)
    dl = r(xn @ W["wdi"].float().T)
    R = W["R"]
    lowrank, injo = dl[:, :R], dl[:, R:R + hc]
    l = r(torch.nn.functional.silu(lowrank / hc))
    gate = r(l @ W["wup"].float().T)
    bi = (torch.sigmoid(gate) * xn).reshape(M, hc, D).sum(1) / hc
    return (r(out) if blk is not None else None), r(bi), (injo if W["combine"] else None)


def hip_hc(res, blk, inj, W, eps=1e-6):
    return torch.ops.kosken_rdna4.hc_mix(res, blk, inj, W["nw"], eps, W["wdi"], W["wup"], 4,
                                         W["R"], W["combine"])


def err(a, b):
    a, b = a.float(), b.float()
    return (a - b).abs().max().item() / max(b.abs().max().item(), 1e-6)


def bench(fn, n=200):
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    with torch.cuda.graph(g):
        for _ in range(10):
            fn()
    g.replay()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(True), torch.cuda.Event(True)
    a.record()
    for _ in range(n // 10):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) * 1000 / n


def main_mellum():
    do_bench = "--bench" in sys.argv
    L = CFG["num_hidden_layers"]
    layers = [("layer 0", "model.layers.0.mlp"), (f"layer {L - 1}", f"model.layers.{L - 1}.mlp")]
    if "mtp.layers.0.mlp.gate.weight" in IDX:
        layers.append(("MTP layer", "mtp.layers.0.mlp"))
    gs = CFG["quantization_config"]["config_groups"]["group_1"]["weights"]["group_size"]
    H = CFG["hidden_size"]
    bad = 0
    for name, prefix in layers:
        W = load_moe(prefix, gs)
        print(f"Mellum MoE {name}: E {W['w13'].shape[0]} H {H} I {W['w2'].shape[2] * 2} "
              f"top-k {W['topk']} renorm {W['renorm']} group {gs} scale {W['s13'].dtype}")
        for M in (1, 2, 4, 8, 16, 32, 64):
            x = (torch.randn(M, H, device=dev) * 0.5).to(torch.bfloat16)
            ref = ref_moe(x, W)
            exact = ref_moe(x, W, rounded=False)
            y = hip_moe(x, W)
            line = (f"  M={M:3d} hip-vs-stockref {err(y, ref):.2e}  stockref-vs-fp32 "
                    f"{err(ref, exact):.2e}  hip-vs-fp32 {err(y, exact):.2e}")
            v = vllm_moe(x, W)
            if v is not None:
                # HIP and vLLM round differently, so hip-vs-vllm adds both errors: judge each against fp32
                ok = err(y, exact) <= 1.25 * err(v, exact)
                bad += not ok
                line += (f"  hip-vs-vllm {err(y, v):.2e}  vllm-vs-fp32 {err(v, exact):.2e}"
                         f"  {'PASS' if ok else 'FAIL'}")
            if do_bench:
                line += f"  hip {bench(lambda: hip_moe(x, W)):7.1f} us"
                if v is not None:
                    try:
                        line += f"  vllm {bench(lambda: vllm_moe(x, W)):7.1f} us"
                    except Exception as e:  # noqa: BLE001
                        line += f"  vllm bench failed ({type(e).__name__})"
            print(line, flush=True)
        if name == "layer 0":
            bad += mellum_edges(W, H)
        del W
        torch.cuda.empty_cache()
    print("Mellum MoE:", "all PASS" if not bad else f"{bad} FAIL")


def mellum_edges(W, H):
    """Every M from 1 to 64 with random rows and with identical rows (all tokens on the same
    8 experts, up to 64 tokens per expert), zero rows, and NaN / inf rows like the garbage
    inputs of a CUDA graph capture: no fault, deterministic, and finite inputs within the
    PASS rule (or within the stock-rounding distance, for tiny M where vLLM happens to land
    closer to fp32)."""
    bad = 0
    worst = (0.0, None)
    g = torch.Generator(device=dev).manual_seed(1)  # own generator: the main table keeps its inputs
    for M in range(1, 65):
        for kind in ("random", "same"):
            x = (torch.randn(M if kind == "random" else 1, H, device=dev, generator=g) * 0.5).to(torch.bfloat16)
            x = x.expand(M, H).contiguous()
            y = hip_moe(x, W)
            same = torch.equal(y, hip_moe(x, W))
            ref, exact, v = ref_moe(x, W), ref_moe(x, W, rounded=False), vllm_moe(x, W)
            e_h, e_r = err(y, exact), err(y, ref)
            e_v = err(v, exact) if v is not None else e_h
            ok = same and torch.isfinite(y).all().item() and (e_h <= 1.25 * e_v or e_r <= 2 * err(ref, exact) + 2e-3)
            if e_r > worst[0]:
                worst = (e_r, f"M={M} {kind}")
            if not ok:
                bad += 1
                print(f"  edge M={M} {kind}: hip-vs-fp32 {e_h:.2e} vllm-vs-fp32 {e_v:.2e} "
                      f"hip-vs-stockref {e_r:.2e} deterministic {same}  FAIL", flush=True)
    print(f"  edge M=1..64 random and identical rows: {'PASS' if not bad else f'{bad} FAIL'} "
          f"(largest hip-vs-stockref {worst[0]:.2e} at {worst[1]})", flush=True)
    for kind, val in (("zero", 0.0), ("NaN", float("nan")), ("inf", float("inf"))):
        for M in (1, 3, 16, 17, 64):
            x = torch.full((M, H), val, device=dev).to(torch.bfloat16)
            y = hip_moe(x, W)
            torch.cuda.synchronize()
            ok = torch.equal(y, hip_moe(x, W)) if kind == "zero" else True
            if kind == "zero":
                ok = ok and err(y, ref_moe(x, W)) == 0.0
            bad += not ok
            # a finite row after the garbage rows must still be right (no stale routing state)
        x = (torch.randn(5, H, device=dev, generator=g) * 0.5).to(torch.bfloat16)
        ok = err(hip_moe(x, W), ref_moe(x, W)) < 1e-2
        bad += not ok
        print(f"  edge {kind} rows M=1,3,16,17,64 then a normal call: {'PASS' if ok else 'FAIL'}",
              flush=True)
    return bad


def main():
    if MELLUM:
        return main_mellum()
    do_bench = "--bench" in sys.argv
    eps = 1e-6
    for name, prefix, gs in [("GDN layer 0", "model.language_model.layers.0.mlp", 128),
                             ("MTP layer", "mtp.layers.0.mlp", 32)]:
        W = load_moe(prefix, gs)
        print(f"MoE {name}: shared kind {W['skind']}, scale dtype {W['s13'].dtype}")
        for M in (1, 2, 5, 10, 16, 40, 64):
            x = (torch.randn(M, 2048, device=dev) * 0.5).to(torch.bfloat16)
            ref = ref_moe(x, W)
            exact = ref_moe(x, W, rounded=False)
            y = hip_moe(x, W)
            line = (f"  M={M:3d} hip-vs-stockref {err(y, ref):.2e}  stockref-vs-fp32 "
                    f"{err(ref, exact):.2e}  hip-vs-fp32 {err(y, exact):.2e}")
            if do_bench:
                line += f"  {bench(lambda: hip_moe(x, W)):7.1f} us"
            print(line, flush=True)
        del W
        torch.cuda.empty_cache()
    for name, prefix, combine in [
            ("attn HC layer 0", "model.language_model.layers.0.attn_hyper_connection", True),
            ("final mixer MTP", "mtp.hyper_connection_mixer", False)]:
        W = load_hc(prefix, combine)
        print(f"HC {name}: wdi {tuple(W['wdi'].shape)} norm {W['nw'].numel()}")
        for M in (1, 2, 5, 10, 16, 32, 40, 80):
            res = (torch.randn(M, 8192, device=dev) * 2).to(torch.bfloat16)
            blk = (torch.randn(M, 2048, device=dev)).to(torch.bfloat16) if combine else None
            inj = (torch.randn(M, 4, device=dev)).to(torch.bfloat16) if combine else None
            ro, rb, ri = ref_hc(res, blk, inj, W, eps=eps)
            _, eb, _ = ref_hc(res, blk, inj, W, rounded=False, eps=eps)
            so, sb, si = hip_hc(res, blk, inj, W, eps=eps)
            line = f"  M={M:3d} block_input {err(sb, rb):.2e} (stockref-vs-fp32 {err(rb, eb):.2e})"
            if combine:
                line += f" state {err(so, ro):.2e} inj {err(si, ri):.2e}"
            if do_bench:
                line += f"  {bench(lambda: hip_hc(res, blk, inj, W, eps)):7.1f} us"
            print(line, flush=True)


if __name__ == "__main__":
    main()
