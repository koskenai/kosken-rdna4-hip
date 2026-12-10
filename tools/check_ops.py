"""Check the kosken_rdna4 ops against fp32 references on real checkpoint weights.

Run inside the vLLM image with the GPU, the HF cache volume and this repo at /src:
  python3 /src/tools/check_ops.py [--bench]
The reference follows the stock rounding points (bf16 outputs of each GEMM) and an exact
fp32 reference shows how far the stock rounding itself moves the result.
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
SNAP = os.environ.get("MODEL_DIR") or glob.glob(
    "/root/.cache/huggingface/hub/models--BarraHome--Qwen4-35B-A3B-W4A16-Kosken/snapshots/*/"
)[0]
SNAP = SNAP.rstrip("/") + "/"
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
    E = 256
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
        wsg=T(f"{prefix}.shared_expert_gate.weight").to(torch.bfloat16).reshape(-1),
        w13=w13.view(torch.uint8), s13=s13, w2=w2.view(torch.uint8), s2=s2, gs=gs,
        w13_i32=w13, w2_i32=w2,
    )
    sp = f"{prefix}.shared_expert"
    if f"{sp}.gate_proj.weight_packed" in IDX:
        g8 = unpack8(T(f"{sp}.gate_proj.weight_packed"))
        u8 = unpack8(T(f"{sp}.up_proj.weight_packed"))
        d8 = unpack8(T(f"{sp}.down_proj.weight_packed"))
        gsc = T(f"{sp}.gate_proj.weight_scale").reshape(-1)
        usc = T(f"{sp}.up_proj.weight_scale").reshape(-1)
        dsc = T(f"{sp}.down_proj.weight_scale").reshape(-1)
        d.update(skind=1, sw13=torch.cat([g8, u8]).contiguous(), sw2=d8.contiguous(),
                 ss13=rbf(torch.cat([gsc, usc])).contiguous(), ss2=rbf(dsc).contiguous())
    else:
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
    tv, ti = p.topk(8, -1)
    tv = tv / tv.sum(-1, keepdim=True)
    out = torch.zeros(x.shape[0], x.shape[1], device=dev)
    I = W["w2_i32"].shape[2] * 8
    cache = {}
    for m in range(x.shape[0]):
        for j in range(8):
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
        x, W["wg"], W["wsg"], W["w13"], W["s13"], W["w2"], W["s2"], W["gs"], 8, True,
        W["sw13"], W["ss13"], W["sw2"], W["ss2"], W["skind"])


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


def main():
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
