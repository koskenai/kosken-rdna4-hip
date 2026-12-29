"""Kosken RDNA4 (gfx1201) decode kernels: fused MoE and fused hyper-connection mix.

The ops are torch.ops.kosken_rdna4.moe_fused and torch.ops.kosken_rdna4.hc_mix.
"""

import os

import torch

_here = os.path.dirname(os.path.abspath(__file__))
torch.ops.load_library(os.path.join(_here, "_C.so"))


@torch.library.register_fake("kosken_rdna4::moe_fused")
def _moe_fused_fake(x, wg, wsg, w13, s13, w2, s2, group_size, topk, renorm, sw13, ss13, sw2,
                    ss2, shared_kind, bias=None, scale=1.0):
    return x.new_empty(x.shape)


@torch.library.register_fake("kosken_rdna4::hc_mix")
def _hc_mix_fake(res, blk, inj, nw, eps, wdi, wup, hc, R, want_inj):
    M, HCD = res.shape
    state = res.new_empty((M, HCD)) if blk is not None else res.new_empty((0,))
    inj_o = res.new_empty((M, hc)) if want_inj else res.new_empty((0,))
    return state, res.new_empty((M, HCD // hc)), inj_o

