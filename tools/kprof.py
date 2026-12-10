"""Per-kernel GPU times of the kosken_rdna4 ops (torch profiler)."""
import sys
sys.path.insert(0, "/src/tools")
import torch
from torch.profiler import ProfilerActivity, profile
import check_ops as C

Ms = [int(a) for a in sys.argv[1:]] or [1, 5]
W = C.load_moe("model.language_model.layers.0.mlp", 128)
H = C.load_hc("model.language_model.layers.0.attn_hyper_connection", True)
for M in Ms:
    x = (torch.randn(M, 2048, device="cuda") * 0.5).to(torch.bfloat16)
    res = (torch.randn(M, 8192, device="cuda") * 2).to(torch.bfloat16)
    blk = torch.randn(M, 2048, device="cuda").to(torch.bfloat16)
    inj = torch.randn(M, 4, device="cuda").to(torch.bfloat16)
    for _ in range(5):
        C.hip_moe(x, W); C.hip_hc(res, blk, inj, H)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        for _ in range(20):
            C.hip_moe(x, W); C.hip_hc(res, blk, inj, H)
        torch.cuda.synchronize()
    print(f"M={M}")
    for e in p.key_averages():
        if e.device_type.name == "CUDA" and e.count >= 20:
            print(f"  {e.device_time_total / e.count:8.1f} us  {e.key[:60]}")
