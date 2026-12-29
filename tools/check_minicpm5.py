"""Check moe_fused on real MiniCPM5 weights against an fp32 reference; prints microseconds per call too.
usage (in the image, repo at /src): MODEL_DIR=/m python3 /src/tools/check_minicpm5.py"""
import json, os, sys, time, torch
from safetensors import safe_open
sys.path.insert(0, "/src")
import kosken_rdna4  # noqa: E402,F401
D = os.environ["MODEL_DIR"] + "/"; C = json.load(open(D + "config.json")); IDX = json.load(open(D + "model.safetensors.index.json"))["weight_map"]
F = {}
def T(n):
    f = IDX[n]; F.setdefault(f, safe_open(D + f, "pt")); return F[f].get_tensor(n)
E, H, I, K, S = C["n_routed_experts"], C["hidden_size"], C["moe_intermediate_size"], C["num_experts_per_tok"], C["routed_scaling_factor"]
dev = "cuda"; bf = lambda t: t.to(torch.bfloat16).float()
u8 = lambda t: t.contiguous().view(torch.uint8)
def q4(p): b = u8(p); return torch.stack([b & 15, b >> 4], -1).reshape(b.shape[0], -1).float() - 8
MS = [int(m) for m in os.environ.get("MS", "1,3,8,48").split(",")]
torch.manual_seed(0); worst = 0
for L in [int(l) for l in os.environ.get("LAYERS", "1,14,27").split(",")]:
    P = f"model.layers.{L}.mlp."; w = {}
    for n in ("gate", "up", "down"):
        w[n] = torch.stack([T(f"{P}experts.{e}.{n}_proj.weight_packed") for e in range(E)]).to(dev); w[n + "s"] = torch.stack([T(f"{P}experts.{e}.{n}_proj.weight_scale") for e in range(E)]).to(dev)
    w13 = torch.cat([w["gate"], w["up"]], 1).contiguous().view(torch.uint8); s13 = torch.cat([w["gates"], w["ups"]], 1).contiguous(); w2 = w["down"].contiguous().view(torch.uint8); s2 = w["downs"].contiguous()
    wg = T(P + "gate.weight").to(dev); bias = T(P + "gate.e_score_correction_bias").float().to(dev)
    i8 = {n: ((u8(T(f"{P}shared_experts.{n}_proj.weight_packed")).to(torch.int16) - 128).to(torch.int8).to(dev), T(f"{P}shared_experts.{n}_proj.weight_scale").float().reshape(-1).to(dev)) for n in ("gate", "up", "down")}
    sw13 = torch.cat([i8["gate"][0], i8["up"][0]]).contiguous(); ss13 = torch.cat([i8["gate"][1], i8["up"][1]]); sw2, ss2 = i8["down"]
    gs = H // s13.shape[2]
    deq = lambda p, s: q4(p) * s.float().repeat_interleave(gs, 1)
    for M in MS:
        x = (torch.randn(M, H, device=dev) * 0.5 + wg[torch.randint(E, (M,), device=dev)].float() * 20).to(torch.bfloat16); xf = x.float()
        for renorm in (True, False):
            sc = (xf @ wg.float().T).sigmoid(); ids = (sc + bias).topk(K, -1)[1]; pw = sc.gather(1, ids); pw = (pw / pw.sum(-1, keepdim=True) if renorm else pw) * S
            def ref(r):
                out = torch.zeros(M, H, device=dev)
                for e in ids.unique().tolist():
                    m, k = (ids == e).nonzero(as_tuple=True); a = xf[m]
                    h = r(torch.nn.functional.silu(r(a @ deq(w["gate"][e], w["gates"][e]).T)) * r(a @ deq(w["up"][e], w["ups"][e]).T))
                    out.index_add_(0, m, r((h @ deq(w["down"][e], w["downs"][e]).T) * pw[m, k][:, None]))
                g = r(xf @ (i8["gate"][0].float() * i8["gate"][1][:, None]).T); u = r(xf @ (i8["up"][0].float() * i8["up"][1][:, None]).T)
                return r(r(out) + r(r(torch.nn.functional.silu(g) * u) @ (sw2.float() * ss2[:, None]).T))
            op = lambda: torch.ops.kosken_rdna4.moe_fused(x, wg, None, w13, s13, w2, s2, gs, K, renorm, sw13, ss13, sw2, ss2, 1, bias, S)
            y = op().float(); exact = ref(lambda t: t); stock = ref(bf); rel = lambda a, b: ((a - b).norm() / b.norm()).item()
            a, b = rel(y, exact), rel(stock, exact); worst = max(worst, a / b)
            t = ""
            if L == 1 and renorm:
                for _ in range(20): op()
                torch.cuda.synchronize(); t0 = time.time()
                for _ in range(200): op()
                torch.cuda.synchronize(); t = f" {(time.time() - t0) / 200 * 1e6:.0f} us"
            if renorm or a > 2 * b: print(f"layer {L} M {M:2d} renorm {renorm}: hip error {a:.5f}, bf16 reference error {b:.5f}{t}", flush=True)
print("PASS" if worst <= 1.5 else "FAIL", "worst ratio", round(worst, 2))
