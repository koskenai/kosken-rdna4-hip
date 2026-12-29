"""vLLM general plugin: routes Qwen4Exp (AMD variant) decode work to the kosken_rdna4 ops.

Loaded in every vLLM process through the `vllm.general_plugins` entry point. Switches:

- KOSKEN_HIP_MOE=1       fused MoE block (router, experts, shared expert) for M <= KOSKEN_MOE_MAX_M
- KOSKEN_HIP_MOE_MELLUM=1  fused MoE block of Mellum (Transformers modeling backend, experimental)
                         for M <= KOSKEN_MELLUM_MAX_M (default 64, the kernel limit: the WMMA expert
                         kernels read each active expert once and beat stock Triton at every M up
                         to 64 on the R9700); defaults to KOSKEN_HIP_MOE
- KOSKEN_HIP_MOE_MINICPM5=1  fused MoE block of MiniCPM5-15B-A2.5B (sigmoid + bias top-16, int8 shared
                         expert) for M <= KOSKEN_MOE_MAX_M; defaults to KOSKEN_HIP_MOE
- KOSKEN_HIP_HC=1        fused hyper-connection mix for M <= KOSKEN_HC_MAX_M
- KOSKEN_DRAFT_VOCAB=K   MTP drafter logits on token ids [0, K) only (greedy drafting); 0 = off

With all switches off nothing is patched and vLLM runs unchanged. Every patched path is a
custom op whose eager body picks the HIP kernels or the stock code by token count, so the
torch.compile graph stays valid for any batch size.

vLLM loads general plugins in every process, also in ones without a GPU (`vllm bench`, the
API server). So register() imports nothing heavy: it installs an import hook, and each patch
runs right after vLLM itself imports the module it changes (Qwen4Exp, or the MoE mixin of
the Transformers modeling backend for Mellum).
"""

import importlib.abc
import os
import sys
import types

import torch

_done = False


def _env_int(name: str, default: int) -> int:
    v = os.environ.get(name, "").strip()
    return int(v) if v else default


def register() -> None:
    global _done
    if _done:
        return
    _done = True
    moe = _env_int("KOSKEN_HIP_MOE", 0)
    mel = _env_int("KOSKEN_HIP_MOE_MELLUM", moe)
    mc5 = _env_int("KOSKEN_HIP_MOE_MINICPM5", moe)
    hc = _env_int("KOSKEN_HIP_HC", 0)
    dv = _env_int("KOSKEN_DRAFT_VOCAB", 0)
    if not (moe or mel or mc5 or hc or dv):
        return
    from vllm.logger import init_logger

    log = init_logger("vllm.kosken_rdna4")
    _patch_cache_key(moe, mel, mc5, hc, dv)
    pkg = "vllm.models.qwen4_exp.amd."
    if moe:
        _on_import(pkg + "model", lambda m: _patch_moe(log, _env_int("KOSKEN_MOE_MAX_M", 64), m))
    if mel:
        _on_import("vllm.model_executor.models.transformers.moe",
                   lambda m: _patch_mellum(log, _env_int("KOSKEN_MELLUM_MAX_M", 64), m))
        _on_import("vllm.model_executor.models.mellum",
                   lambda m: _patch_mellum_native(log, _env_int("KOSKEN_MELLUM_MAX_M", 64), m))
    if mc5:
        _on_import("vllm.models.minicpm5_moe.nvidia.model",
                   lambda m: _patch_minicpm5(log, _env_int("KOSKEN_MOE_MAX_M", 64), m))
    if hc:
        _on_import(pkg + "hyperconnection", lambda m: _patch_hc(log, _env_int("KOSKEN_HC_MAX_M", 16), m))
    if dv:
        _on_import(pkg + "mtp", lambda m: _patch_draft_vocab(log, dv, m))


# ---------------------------------------------------------------- deferred patching

_hooks: dict = {}
_ops_state: list = []  # [] not tried, [True] loaded, [False] failed


def _ops_loaded(log) -> bool:
    if not _ops_state:
        try:
            import kosken_rdna4  # noqa: F401  (loads _C.so and the fake impls)
            _ops_state.append(True)
        except Exception as e:  # noqa: BLE001
            log.warning("kosken_rdna4: ops failed to load (%s); stock vLLM paths stay", e)
            _ops_state.append(False)
    return _ops_state[0]


def _run_hook(name, module):
    for fn in _hooks.pop(name, []):
        fn(module)


class _Finder(importlib.abc.MetaPathFinder):
    """Wraps the loader of a hooked module so the patch runs right after the module body."""

    def find_spec(self, name, path, target=None):
        if name not in _hooks:
            return None
        for f in sys.meta_path:
            if f is self or not hasattr(f, "find_spec"):
                continue
            spec = f.find_spec(name, path, target)
            if spec is not None:
                break
        else:
            return None
        loader = spec.loader
        stock = loader.exec_module

        def exec_module(module):
            stock(module)
            _run_hook(name, module)

        loader.exec_module = exec_module
        return spec


def _on_import(name, fn):
    if name in sys.modules:
        fn(sys.modules[name])
        return
    _hooks.setdefault(name, []).append(fn)
    if not any(isinstance(f, _Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, _Finder())


# ---------------------------------------------------------------- compile cache key


def _patch_cache_key(moe, mel, mc5, hc, dv):
    """Put the switches into vLLM's AOT compile cache key.

    The key holds only vLLM's own env vars and config, so without this a graph traced with
    the stock forward would be loaded with the switches on (and the reverse), silently.
    """
    from vllm.compilation import caching

    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "_C.so"), "rb") as f:
        import hashlib
        so = hashlib.sha256(f.read()).hexdigest()[:16]
    with open(os.path.abspath(__file__), "rb") as f:
        py = hashlib.sha256(f.read()).hexdigest()[:16]
    factor = (f"kosken_rdna4 moe={moe}/{_env_int('KOSKEN_MOE_MAX_M', 64)} mellum={mel}/{_env_int('KOSKEN_MELLUM_MAX_M', 64)} "
              f"mc5={mc5} hc={hc}/{_env_int('KOSKEN_HC_MAX_M', 16)} dv={dv} so={so} py={py}")
    stock = caching.aot_compile_hash_factors

    def aot_compile_hash_factors(vllm_config):
        return stock(vllm_config) + [factor]

    caching.aot_compile_hash_factors = aot_compile_hash_factors


# ---------------------------------------------------------------- MoE


def _linear_int8(lin):
    """int8 codes [N, K] and fp32 per-row scales of an RDNAW8A16 linear, else None."""
    q = s = None
    for _, t in list(lin.named_parameters(recurse=False)) + list(lin.named_buffers(recurse=False)):
        if t.dtype == torch.int8 and t.dim() == 2:
            q = t
    if q is None:
        return None
    for _, t in list(lin.named_parameters(recurse=False)) + list(lin.named_buffers(recurse=False)):
        if t.is_floating_point() and t.numel() == q.shape[0]:
            s = t
    if s is None or q.stride(1) != 1 or q.stride(0) != q.shape[1]:
        return None
    return q, s.reshape(-1).float().contiguous()


def _prepare_moe(block):
    """Collect the tensors of one MoE block, or return the reason it cannot use HIP."""
    # block.experts may be a runner that wraps the FusedMoE layer: find the module holding the weights
    ex = next((m for m in block.experts.modules() if hasattr(m, "w13_weight_packed")), None)
    if ex is None:
        ex = next((getattr(block.experts, a) for a in dir(block.experts)
                   if not a.startswith("__") and hasattr(getattr(block.experts, a, None), "w13_weight_packed")), None)
    if ex is None:
        return f"no w13_weight_packed under {type(block.experts).__name__}"
    if getattr(block, "tp_size", 1) != 1 or getattr(block, "ep_size", 1) != 1:
        return "tensor or expert parallel"
    if getattr(block, "is_sequence_parallel", False) or getattr(block, "enable_eplb", False):
        return "sequence parallel or EPLB"
    if block.shared_expert is None:
        return "fused shared expert"
    if not hasattr(ex, "w13_weight_packed") or not hasattr(ex, "w13_weight_scale"):
        return f"experts {type(getattr(ex, 'quant_method', None)).__name__} have no WNA16 weights"
    zp = getattr(ex, "w13_weight_zero_point", None)
    if zp is not None and zp.numel() > 0 and getattr(getattr(ex, "quant_method", None), "symmetric", True) is False:
        return "asymmetric experts"
    w13, w2 = ex.w13_weight_packed, ex.w2_weight_packed
    s13, s2 = ex.w13_weight_scale, ex.w2_weight_scale
    # Triton WNA16 layout: uint8 [E, 2I, H/2] (N-first, two int4 codes per byte, code = q + 8)
    if w13.dtype != torch.uint8 or w13.dim() != 3 or w2.dtype != torch.uint8 or not w13.is_contiguous():
        return f"w13 {w13.dtype} {tuple(w13.shape)}"
    E, N2, Hh = w13.shape
    H, I = Hh * 2, N2 // 2
    if H != 2048 or I != 512 or E > 256:
        return f"shape E={E} H={H} I={I}"
    gs = H // s13.shape[2]
    wg = block.gate.weight
    wsg = block.shared_expert_gate.weight
    sh = block.shared_expert
    k = {}
    i8 = _linear_int8(sh.gate_up_proj)
    if i8 is not None:
        d8 = _linear_int8(sh.down_proj)
        if d8 is None:
            return "shared down_proj is not int8"
        k.update(skind=1, sw13=i8[0], ss13=i8[1], sw2=d8[0], ss2=d8[1])
    elif getattr(sh.gate_up_proj, "weight", None) is not None and sh.gate_up_proj.weight.dtype == torch.bfloat16:
        k.update(skind=2, sw13=sh.gate_up_proj.weight, ss13=None, sw2=sh.down_proj.weight, ss2=None)
    else:
        return "shared expert format"
    k.update(
        wg=wg if wg.dtype == torch.bfloat16 else wg.to(torch.bfloat16),
        wsg=(wsg if wsg.dtype == torch.bfloat16 else wsg.to(torch.bfloat16)).reshape(-1),
        w13=w13, s13=s13, w2=w2, s2=s2, gs=gs, topk=block._kosken_topk,
        renorm=block._kosken_renorm,
    )
    if k["topk"] > 8:
        return f"top_k {k['topk']}"
    return k


def _patch_moe(log, max_m, qm):
    if not _ops_loaded(log):
        return
    from vllm.forward_context import get_forward_context
    from vllm.utils.torch_utils import _USE_LAYERNAME, direct_register_custom_op

    Block = qm.Qwen4ExpSparseMoeBlock
    stock_forward = Block.forward
    stock_init = Block.__init__

    def run(x: torch.Tensor, layer_name: str) -> torch.Tensor:
        block = get_forward_context().no_compile_layers[layer_name]
        k = block._kosken
        if k is None:
            k = block._kosken = _prepare_moe(block)
            if isinstance(k, str):
                log.warning("kosken_rdna4: %s MoE stays stock: %s", block._kosken_prefix, k)
            else:
                log.info_once("kosken_rdna4: HIP MoE on for M <= %d", max_m)
        if isinstance(k, str) or x.shape[0] > max_m or x.shape[0] == 0:
            return stock_forward(block, x)
        if not _USE_LAYERNAME:
            # the stock path would consume one slot of the per-forward MoE layer counter
            get_forward_context().moe_layer_index += 1
        return torch.ops.kosken_rdna4.moe_fused(
            x.contiguous(), k["wg"], k["wsg"], k["w13"], k["s13"], k["w2"], k["s2"], k["gs"],
            k["topk"], k["renorm"], k["sw13"], k["ss13"], k["sw2"], k["ss2"], k["skind"])

    def fake(x: torch.Tensor, layer_name: str) -> torch.Tensor:
        return x.new_empty(x.shape)

    direct_register_custom_op(op_name="kosken_moe_block", op_func=run, fake_impl=fake,
                              mutates_args=[])

    def __init__(self, vllm_config, prefix="", reduce_results=True):
        stock_init(self, vllm_config=vllm_config, prefix=prefix, reduce_results=reduce_results)
        cfg = vllm_config.model_config.hf_text_config
        self._kosken = None
        self._kosken_renorm = bool(getattr(cfg, "norm_topk_prob", True))
        self._kosken_topk = int(cfg.num_experts_per_tok)
        self._kosken_prefix = prefix
        self._kosken_name = f"{prefix}.kosken_moe"
        ctx = vllm_config.compilation_config.static_forward_context
        if self._kosken_name in ctx:
            raise ValueError(f"duplicate layer name {self._kosken_name}")
        ctx[self._kosken_name] = self

    def forward(self, hidden_states, already_sequence_parallel=False):
        if self.is_sequence_parallel or hidden_states.dim() != 2:
            return stock_forward(self, hidden_states, already_sequence_parallel)
        return torch.ops.vllm.kosken_moe_block(hidden_states, self._kosken_name)

    Block.__init__ = __init__
    Block.forward = forward
    log.info("kosken_rdna4: MoE block patched (max M %d)", max_m)


# ---------------------------------------------------------------- Mellum MoE (Transformers backend)
#
# vLLM serves MellumForCausalLM (and its MTP draft) through the Transformers modeling backend.
# MoEMixin.replace_modules swaps each MellumSparseMoeBlock's experts for a MoERunner; when its
# MoEBlockFuser matches (it does for Mellum), the block forward is rewritten to
# `_run_moe(self.experts, x)` and the runner owns the gate (GateLinear, softmax top-k, renorm).
# Otherwise the HF forward stays and the HF MellumTopKRouter routes. Both cases end here: after
# replace_modules, the forward of every Mellum MoE block becomes a custom op that runs
# kosken_rdna4.moe_fused (no shared expert) for M <= max_m and the saved stock forward above it.

_MELLUM_H, _MELLUM_I = 2304, 896


def _mellum_routing(block, runner):
    """(router weight, top-k, renorm) of a Mellum MoE block, or the reason it cannot use HIP."""
    rgate = getattr(runner, "gate", None)
    if rgate is not None:
        # vLLM routing: GateLinear in the runner, FusedTopKRouter (softmax top-k)
        router = getattr(runner, "router", None)
        if type(router).__name__ != "FusedTopKRouter":
            return f"router {type(router).__name__}"
        if getattr(router, "scoring_func", None) != "softmax":
            return f"scoring {getattr(router, 'scoring_func', None)}"
        if getattr(router, "eplb_state", None) is not None:
            return "EPLB"
        if getattr(runner, "shared_expert_gate", None) is not None or getattr(runner, "_shared_experts", None) is not None:
            return "shared expert"
        if float(getattr(runner, "routed_scaling_factor", 1.0)) != 1.0:
            return f"routed_scaling_factor {runner.routed_scaling_factor}"
        if getattr(rgate, "bias", None) is not None or getattr(rgate, "e_score_correction_bias", None) is not None:
            return "router bias"
        od = getattr(rgate, "out_dtype", None)
        if od not in (None, torch.bfloat16):
            return f"router logits dtype {od}"
        if rgate is not getattr(block, "gate", rgate):
            return "gate of the block is not the runner's gate"
        return rgate.weight, int(router.top_k), bool(router.renormalize)
    # HF routing: the block forward calls MellumTopKRouter, the runner gets the top-k ids
    hgate = getattr(block, "gate", None)
    if type(hgate).__name__ != "MellumTopKRouter":
        return f"gate {type(hgate).__name__}"
    if float(getattr(runner, "routed_scaling_factor", 1.0)) != 1.0:
        return f"routed_scaling_factor {runner.routed_scaling_factor}"
    return hgate.weight, int(hgate.top_k), bool(hgate.norm_topk_prob)


def _prepare_mellum(block):
    """Collect the tensors of one Mellum MoE block, or return the reason it cannot use HIP."""
    runner = block.experts
    cfg = getattr(runner, "moe_config", None)
    if cfg is None:
        return f"experts {type(runner).__name__} are not a MoERunner"
    if cfg.tp_size != 1 or cfg.ep_size != 1 or cfg.dp_size != 1:
        return "tensor, expert or data parallel"
    if cfg.is_sequence_parallel or cfg.moe_parallel_config.enable_eplb:
        return "sequence parallel or EPLB"
    if getattr(cfg.activation, "value", cfg.activation) != "silu" or getattr(cfg, "has_bias", False):
        return f"activation {cfg.activation}, bias {getattr(cfg, 'has_bias', False)}"
    if getattr(cfg, "is_lora_enabled", False):
        return "LoRA"
    ex = next((m for m in runner.modules() if hasattr(m, "w13_weight_packed")), None)
    if ex is None:
        return f"no w13_weight_packed under {type(runner).__name__}"
    qm = getattr(ex, "quant_method", None)
    if not hasattr(ex, "w13_weight_scale") or not hasattr(ex, "w2_weight_scale"):
        return f"experts {type(qm).__name__} have no WNA16 weights"
    if getattr(qm, "num_bits", 4) != 4 or getattr(qm, "symmetric", True) is False:
        return f"experts {type(qm).__name__}: bits {getattr(qm, 'num_bits', None)}, symmetric {getattr(qm, 'symmetric', None)}"
    zp = getattr(ex, "w13_weight_zero_point", None)
    if zp is not None and zp.numel() > 0:
        return "experts with zero points"
    if getattr(ex, "w13_bias", None) is not None:
        return "experts with bias"
    w13, w2 = ex.w13_weight_packed, ex.w2_weight_packed
    s13, s2 = ex.w13_weight_scale, ex.w2_weight_scale
    # Triton WNA16 layout: uint8 [E, 2I, H/2] and [E, H, I/2] (N-first, two int4 codes per byte, code = q + 8)
    if (w13.dtype != torch.uint8 or w2.dtype != torch.uint8 or w13.dim() != 3 or w2.dim() != 3
            or not w13.is_contiguous() or not w2.is_contiguous()):
        return f"w13 {w13.dtype} {tuple(w13.shape)}, w2 {w2.dtype} {tuple(w2.shape)}"
    E, N2, Hh = w13.shape
    H, I = Hh * 2, N2 // 2
    if H != _MELLUM_H or I != _MELLUM_I or E > 256 or tuple(w2.shape) != (E, H, I // 2):
        return f"shape E={E} H={H} I={I} w2 {tuple(w2.shape)}"
    if s13.dim() != 3 or s2.dim() != 3 or s13.shape[:2] != (E, 2 * I) or s2.shape[:2] != (E, H):
        return f"scales {tuple(s13.shape)} {tuple(s2.shape)}"
    if s13.dtype not in (torch.bfloat16, torch.float16) or s2.dtype != s13.dtype:
        return f"scale dtype {s13.dtype}/{s2.dtype}"
    if not s13.is_contiguous() or not s2.is_contiguous():
        return "scales not contiguous"
    if H % s13.shape[2] or I % s2.shape[2]:
        return f"groups {s13.shape[2]} / {s2.shape[2]}"
    gs = H // s13.shape[2]
    if I // s2.shape[2] != gs or gs < 32 or gs % 32:
        return f"group size {gs} (w13) / {I // s2.shape[2]} (w2)"
    r = _mellum_routing(block, runner)
    if isinstance(r, str):
        return r
    wg, topk, renorm = r
    if wg.dtype != torch.bfloat16 or tuple(wg.shape) != (E, H) or not wg.is_contiguous():
        return f"router weight {wg.dtype} {tuple(wg.shape)}"
    if topk > 8:
        return f"top_k {topk}"
    return dict(wg=wg, w13=w13, s13=s13, w2=w2, s2=s2, gs=gs, topk=topk, renorm=renorm, E=E)


_mellum_op_done: list = []


def _mellum_op(log, max_m):
    """Register torch.ops.vllm.kosken_mellum_moe_block once; return the block forward that calls it."""
    if _mellum_op_done:
        return _mellum_op_done[0]
    from vllm.forward_context import get_forward_context
    from vllm.utils.torch_utils import _USE_LAYERNAME, direct_register_custom_op

    def stock(block, x):
        if block._kosken_native:
            # the native vLLM block takes [tokens, H]
            return block._kosken_stock(x)
        # the stock forward (HF or rewritten by MoEBlockFuser) takes [batch, seq, H]
        return block._kosken_stock(x.unsqueeze(0)).reshape(x.shape)

    def run(x: torch.Tensor, layer_name: str) -> torch.Tensor:
        block = get_forward_context().no_compile_layers[layer_name]
        k = block._kosken
        if k is None:
            k = block._kosken = _prepare_mellum(block)
            if isinstance(k, str):
                log.warning("kosken_rdna4: Mellum MoE %s stays stock: %s", block._kosken_prefix, k)
            else:
                log.info_once("kosken_rdna4: HIP MoE on for Mellum (E %d, H %d, I %d, top-k %d, "
                              "group %d) for M <= %d", k["E"], _MELLUM_H, _MELLUM_I, k["topk"],
                              k["gs"], max_m)
        if isinstance(k, str) or x.shape[0] > max_m or x.shape[0] == 0:
            return stock(block, x)
        if not _USE_LAYERNAME:
            # the stock path would consume one slot of the per-forward MoE layer counter
            get_forward_context().moe_layer_index += 1
        return torch.ops.kosken_rdna4.moe_fused(
            x.contiguous(), k["wg"], None, k["w13"], k["s13"], k["w2"], k["s2"], k["gs"],
            k["topk"], k["renorm"], None, None, None, None, 0)

    def fake(x: torch.Tensor, layer_name: str) -> torch.Tensor:
        return x.new_empty(x.shape)

    direct_register_custom_op(op_name="kosken_mellum_moe_block", op_func=run, fake_impl=fake,
                              mutates_args=[])

    def forward(self, hidden_states):
        if hidden_states.shape[-1] != _MELLUM_H:
            return self._kosken_stock(hidden_states)
        x = hidden_states.reshape(-1, hidden_states.shape[-1])
        out = torch.ops.vllm.kosken_mellum_moe_block(x, self._kosken_name)
        return out.reshape(hidden_states.shape)

    _mellum_op_done.append(forward)
    return forward


def _mellum_register_block(b, name, forward, ctx, native):
    b._kosken = None
    b._kosken_native = native
    b._kosken_prefix = name.removesuffix(".experts")
    b._kosken_name = f"{name}.kosken_moe"
    if b._kosken_name in ctx:
        raise ValueError(f"duplicate layer name {b._kosken_name}")
    ctx[b._kosken_name] = b
    b._kosken_stock = b.forward  # the fused (instance) forward if MoEBlockFuser rewrote it
    b.forward = types.MethodType(forward, b)


def _patch_mellum_native(log, max_m, mm):
    """Native vLLM Mellum (vllm/model_executor/models/mellum.py): HIP path for its MoE blocks."""
    if not _ops_loaded(log):
        return
    from vllm.config import get_current_vllm_config

    forward = _mellum_op(log, max_m)
    Block = mm.MellumSparseMoeBlock
    stock_init = Block.__init__

    def __init__(self, *args, **kwargs):
        stock_init(self, *args, **kwargs)
        runner = self.experts
        name = getattr(runner, "layer_name", None)
        if name is None or getattr(runner, "moe_config", None) is None:
            log.warning("kosken_rdna4: Mellum MoE stays stock: experts %s are not a MoERunner",
                        type(runner).__name__)
            return
        if self.is_sequence_parallel:
            log.warning("kosken_rdna4: Mellum MoE %s stays stock: sequence parallel", name)
            return
        ctx = get_current_vllm_config().compilation_config.static_forward_context
        _mellum_register_block(self, name, forward, ctx, native=True)
        log.info_once("kosken_rdna4: Mellum MoE (native) blocks on the HIP path (max M %d)", max_m)

    Block.__init__ = __init__
    log.info("kosken_rdna4: Mellum MoE (native) patched (max M %d)", max_m)


def _patch_mellum(log, max_m, tm):
    if not _ops_loaded(log):
        return
    from vllm.config import get_current_vllm_config

    forward = _mellum_op(log, max_m)
    Mixin = tm.MoEMixin
    stock_replace = Mixin.replace_modules

    def replace_modules(self):
        stock_replace(self)
        blocks = [b for b in getattr(self, "mlp_layers", [])
                  if type(b).__name__ == "MellumSparseMoeBlock"]
        if not blocks:
            return
        ctx = get_current_vllm_config().compilation_config.static_forward_context
        n = 0
        for b in blocks:
            runner = b.experts
            name = getattr(runner, "layer_name", None)
            cfg = getattr(runner, "moe_config", None)
            if name is None or cfg is None:
                log.warning("kosken_rdna4: Mellum MoE stays stock: experts %s are not a MoERunner",
                            type(runner).__name__)
                continue
            if cfg.is_sequence_parallel:
                log.warning("kosken_rdna4: Mellum MoE %s stays stock: sequence parallel", name)
                continue
            _mellum_register_block(b, name, forward, ctx, native=False)
            n += 1
        log.info("kosken_rdna4: Mellum MoE: %d of %d blocks on the HIP path (max M %d)",
                 n, len(blocks), max_m)

    Mixin.replace_modules = replace_modules
    log.info("kosken_rdna4: Mellum MoE (Transformers backend) patched (max M %d)", max_m)


# ---------------------------------------------------------------- MiniCPM5 MoE


def _prepare_minicpm5(block):
    """Collect the tensors of one MiniCPM5 MoE block, or return the reason it cannot use HIP."""
    runner = block.experts
    if block.tp_size != 1 or block.ep_size != 1 or block.is_sequence_parallel or block.enable_eplb:
        return "tensor, expert or sequence parallel, or EPLB"
    if getattr(getattr(runner, "moe_config", None), "is_lora_enabled", False):
        return "LoRA"
    ex = next((m for m in runner.modules() if hasattr(m, "w13_weight_packed")), None)
    if ex is None or not hasattr(ex, "w13_weight_scale") or not hasattr(ex, "w2_weight_scale"):
        return f"no WNA16 experts under {type(runner).__name__}"
    qm = getattr(ex, "quant_method", None)
    if getattr(qm, "num_bits", 4) != 4 or getattr(qm, "symmetric", True) is False:
        return "experts are not symmetric int4"
    w13, w2, s13, s2 = ex.w13_weight_packed, ex.w2_weight_packed, ex.w13_weight_scale, ex.w2_weight_scale
    if w13.dtype != torch.uint8 or w2.dtype != torch.uint8 or w13.dim() != 3 or w2.dim() != 3:
        return f"w13 {w13.dtype} {tuple(w13.shape)}, w2 {w2.dtype} {tuple(w2.shape)}"
    E, N2, Hh = w13.shape
    H, I = Hh * 2, N2 // 2
    if H != 2048 or I != 512 or E > 256 or tuple(w2.shape) != (E, H, I // 2):
        return f"shape E={E} H={H} I={I} w2 {tuple(w2.shape)}"
    if s13.dtype not in (torch.bfloat16, torch.float16) or s2.dtype != s13.dtype:
        return f"scale dtype {s13.dtype}/{s2.dtype}"
    if not all(t.is_contiguous() for t in (w13, w2, s13, s2)):
        return "expert weights not contiguous"
    if s13.shape[:2] != (E, 2 * I) or s2.shape[:2] != (E, H) or H % s13.shape[2] or I % s2.shape[2]:
        return f"scales {tuple(s13.shape)} {tuple(s2.shape)}"
    gs = H // s13.shape[2]
    if I // s2.shape[2] != gs or gs < 32 or gs % 32:
        return f"group size {gs} / {I // s2.shape[2]}"
    router = getattr(runner, "router", None)
    if getattr(router, "scoring_func", None) != "sigmoid" or getattr(router, "num_expert_group", 1) not in (None, 1):
        return f"router {type(router).__name__} {getattr(router, 'scoring_func', None)}"
    if int(router.top_k) > 16:
        return f"top_k {router.top_k}"
    bias = block.gate.e_score_correction_bias
    if bias is None or bias.numel() != E:
        return "no router bias"
    wg = block.gate.weight
    wg_bf = wg.to(torch.bfloat16).contiguous()
    if tuple(wg.shape) != (E, H) or not torch.equal(wg_bf.to(wg.dtype), wg):
        return "router weight is not exact in bf16"
    sh = block.shared_experts
    if sh is None:
        return "no separate shared expert"
    up, dn = _linear_int8(sh.gate_up_proj), _linear_int8(sh.down_proj)
    if up is None or dn is None or tuple(up[0].shape) != (2 * I, H) or tuple(dn[0].shape) != (H, I):
        return "shared expert is not int8 of the routed size"
    return dict(wg=wg_bf, w13=w13, s13=s13, w2=w2, s2=s2, gs=gs, topk=int(router.top_k),
                renorm=bool(router.renormalize), sw13=up[0], ss13=up[1], sw2=dn[0], ss2=dn[1],
                bias=bias.detach().float().contiguous(), scale=float(block.routed_scaling_factor))


def _patch_minicpm5(log, max_m, mm):
    if not _ops_loaded(log):
        return
    from vllm.forward_context import get_forward_context
    from vllm.utils.torch_utils import _USE_LAYERNAME, direct_register_custom_op

    def run(x: torch.Tensor, layer_name: str) -> torch.Tensor:
        block = get_forward_context().no_compile_layers[layer_name]
        k = block._kosken
        if k is None:
            k = block._kosken = _prepare_minicpm5(block)
            if isinstance(k, str):
                log.warning("kosken_rdna4: MiniCPM5 MoE %s stays stock: %s", layer_name, k)
            else:
                log.info_once("kosken_rdna4: HIP MoE on for MiniCPM5 (top-k %d, renorm %s, scale %s, group %d) "
                              "for M <= %d", k["topk"], k["renorm"], k["scale"], k["gs"], max_m)
        if isinstance(k, str) or x.shape[0] > max_m or x.shape[0] == 0:
            return block._kosken_stock(x)
        if not _USE_LAYERNAME:
            get_forward_context().moe_layer_index += 1
        return torch.ops.kosken_rdna4.moe_fused(
            x.contiguous(), k["wg"], None, k["w13"], k["s13"], k["w2"], k["s2"], k["gs"], k["topk"],
            k["renorm"], k["sw13"], k["ss13"], k["sw2"], k["ss2"], 1, k["bias"], k["scale"])

    def fake(x: torch.Tensor, layer_name: str) -> torch.Tensor:
        return x.new_empty(x.shape)

    direct_register_custom_op(op_name="kosken_minicpm5_moe_block", op_func=run, fake_impl=fake,
                              mutates_args=[])

    def moe_forward(self, hidden_states):
        return torch.ops.vllm.kosken_minicpm5_moe_block(hidden_states, self._kosken_name)

    Layer = mm.MiniCPM5DecoderLayer
    stock_init = Layer.__init__

    def __init__(self, vllm_config, prefix):
        stock_init(self, vllm_config, prefix)
        b = self.mlp
        if not isinstance(b, mm.DeepseekV2MoE):
            return
        b._kosken = None
        b._kosken_name = f"{prefix}.mlp.kosken_moe"
        ctx = vllm_config.compilation_config.static_forward_context
        if b._kosken_name in ctx:
            raise ValueError(f"duplicate layer name {b._kosken_name}")
        ctx[b._kosken_name] = b
        b._kosken_stock = b.forward
        b.forward = types.MethodType(moe_forward, b)

    Layer.__init__ = __init__
    log.info("kosken_rdna4: MiniCPM5 MoE patched (max M %d)", max_m)


# ---------------------------------------------------------------- HC


def _patch_hc(log, max_m, hm):
    if not _ops_loaded(log):
        return
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
    from vllm.utils.torch_utils import direct_register_custom_op

    GR = hm.GatedResidual
    stock_mix = GR.mix
    stock_cam = GR.combine_and_mix

    def stock_chain(res, blk, inj, nw, wdi, wup, eps, hc, R, want_inj):
        if blk is not None:
            state, xn = hm.hc_combine_norm(res, blk, inj, nw, eps, hc)
        else:
            state, xn = res.new_empty(0), hm.grouped_gemma_rmsnorm(res, nw, eps, hc)
        down = rocm_unquantized_gemm_impl(xn, wdi)
        lowrank = hm.hc_silu(down[:, :R].contiguous(), hc)
        gate = rocm_unquantized_gemm_impl(lowrank, wup)
        bi = hm.hc_gate_mix(xn, gate, hc)
        injo = down[:, R:R + hc].contiguous() if want_inj else res.new_empty(0)
        return state, bi, injo

    def run(res: torch.Tensor, blk: torch.Tensor | None, inj: torch.Tensor | None,
            nw: torch.Tensor, wdi: torch.Tensor, wup: torch.Tensor, eps: float, hc: int,
            R: int, want_inj: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if res.shape[0] == 0 or res.shape[0] > max_m:
            return stock_chain(res, blk, inj, nw, wdi, wup, eps, hc, R, want_inj)
        log.info_once("kosken_rdna4: HIP hyper-connection mix running")
        return torch.ops.kosken_rdna4.hc_mix(res, blk, inj, nw, eps, wdi, wup, hc, R, want_inj)

    def fake(res, blk, inj, nw, wdi, wup, eps, hc, R, want_inj):
        M, HCD = res.shape
        state = res.new_empty((M, HCD)) if blk is not None else res.new_empty(0)
        injo = res.new_empty((M, hc)) if want_inj else res.new_empty(0)
        return state, res.new_empty((M, HCD // hc)), injo

    direct_register_custom_op(op_name="kosken_hc_mix", op_func=run, fake_impl=fake,
                              mutates_args=[])

    def usable(self, x):
        ok = getattr(self, "_kosken_ok", None)
        if ok is None:
            ok = (
                self.hidden_size == 2048 and self.hc_count == 4 and self.hc_lowrank == 256
                and x.dtype == torch.bfloat16
                and isinstance(self.input_mix_weight_up, hm.ReplicatedLinear)
                and (not self.use_combine or isinstance(self.input_mix_weight_down_block_inject,
                                                        hm.MergedColumnParallelLinear))
            )
            self._kosken_ok = ok
        return ok and x.dim() == 2

    def wdi(self):
        return (self.input_mix_weight_down_block_inject.weight if self.use_combine
                else self.input_mix_weight_down.weight)

    def mix(self, hidden_states):
        if not usable(self, hidden_states):
            return stock_mix(self, hidden_states)
        _, bi, injo = torch.ops.vllm.kosken_hc_mix(
            hidden_states, None, None, self.hc_norm.weight, wdi(self),
            self.input_mix_weight_up.weight, self.config.rms_norm_eps, self.hc_count,
            self.hc_lowrank, self.use_combine)
        return hidden_states, bi, (injo if self.use_combine else None)

    def combine_and_mix(self, hidden_states, prev_block_output, prev_injection):
        if not usable(self, hidden_states):
            return stock_cam(self, hidden_states, prev_block_output, prev_injection)
        state, bi, injo = torch.ops.vllm.kosken_hc_mix(
            hidden_states, prev_block_output, prev_injection, self.hc_norm.weight, wdi(self),
            self.input_mix_weight_up.weight, self.config.rms_norm_eps, self.hc_count,
            self.hc_lowrank, self.use_combine)
        return state, bi, (injo if self.use_combine else None)

    GR.mix = mix
    GR.combine_and_mix = combine_and_mix
    log.info("kosken_rdna4: hyper-connection mix patched (max M %d)", max_m)


# ---------------------------------------------------------------- MTP draft vocabulary


def _patch_draft_vocab(log, K, mm):
    from vllm.config import get_current_vllm_config

    MTP = mm.Qwen4ExpMTP
    stock_logits = MTP.compute_logits
    stock_init = MTP.__init__

    def __init__(self, *a, **kw):
        stock_init(self, *a, **kw)
        sc = get_current_vllm_config().speculative_config
        method = getattr(sc, "draft_sample_method", None) if sc is not None else None
        self._kosken_dv = K if method in (None, "greedy") else 0
        if not self._kosken_dv:
            log.info("kosken_rdna4: draft vocab off (draft_sample_method %s)", method)

    def compute_logits(self, hidden_states, spec_step_idx=0):
        K_ = getattr(self, "_kosken_dv", 0)
        head = self.lm_head
        kern = getattr(getattr(head, "scheme", None), "kernel", None)
        if kern is None:
            kern = getattr(getattr(head, "quant_method", None), "kernel", None)
        if not K_ or kern is None or not hasattr(kern, "_get_weight_params"):
            log.info_once("kosken_rdna4: draft vocab not used: lm_head %s, quant %s",
                          type(head).__name__, type(getattr(head, "quant_method", None)).__name__)
            return stock_logits(self, hidden_states, spec_step_idx)
        w_q, w_s, _ = kern._get_weight_params(head)
        if w_q.dtype != torch.int8 or K_ >= w_q.shape[0]:
            log.info_once("kosken_rdna4: draft vocab not used: weight %s %s", w_q.dtype, tuple(w_q.shape))
            return stock_logits(self, hidden_states, spec_step_idx)
        log.info_once("kosken_rdna4: draft logits on %d of %d ids", K_, w_q.shape[0])
        from vllm.utils.platform_utils import num_compute_units
        x = hidden_states.reshape(-1, hidden_states.shape[-1])
        return torch.ops.vllm.rdna_w8a16_apply(x, w_q[:K_], w_s[:K_], None, num_compute_units())

    MTP.__init__ = __init__
    MTP.compute_logits = compute_logits
    log.info("kosken_rdna4: MTP draft vocab %d patched", K)
