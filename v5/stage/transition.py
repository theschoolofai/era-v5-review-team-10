"""Stage transitions for v5prod (the lead 30 Nov): dense -> MoE upcycle (D02) and depth growth (V4 mapping), as an OFFLINE world-1 step between two runs.
[v5prod/v5/stage/transition.py] New file; the harness copy's X26 growth (ke2gram_mhar patch_x26_grow.py) is the reference for the optimizer-state flag.

A TRANSITION = restore the old stage's checkpoint into a plain world-1 model (an EP / ZeRO checkpoint restores there: X38 gate R1), convert the model, carry the optimizer
state by parameter name (flag "copy" | "reset" for the NEW parameters, X26 arms; parameters that exist in both stages always keep their state), save a NEW stage checkpoint
(model, optimizer, trainer state: step, loader position, LR peaks, Memory Stream carry), and resume from it at any world size and layout (EP, ZeRO, the checkpoint view).
UPCYCLE (D02, decided): every dense SwiGLU FFN -> MoEFFN via v5.model.init.upcycle_ffn_to_moe (fine-grained A/B halves, perturbation seeded by (seed, layer, expert), routed
W_down x epsilon, shared expert = full clone). CE is unchanged exactly at epsilon 0 (gated); at epsilon 0.1 the routed branch adds an O(epsilon) term (reported). The MTP block
stays dense (decided). Router: fresh init (moe.py). Optimizer "copy": shared expert <- the dense FFN's state; routed expert e <- its half's state (W_down state x epsilon).
DEPTH (decided mapping V4 5B->9B: [0..7, 0..3, 0..7]): new block k is a deep copy of old block mapping[k]; the FIRST occurrence of each old block is the original, the others
are COPIES. KE-gram stays on the original only, with its scale 1/sqrt(2 N) kept at the seed depth (V5Config.kegram_scale_depth; the harness X26 growth did the same). identity_gate=True (arm (a), default off) gives the copies a zero-init gate on the block delta (V5Config.depth_gate_layers):
exact in the plain stacks; in the midpoint stacks not exact (zero delta averages the state pair), reported. Optimizer "copy": copies <- clone of the source block's state."""
from __future__ import annotations
import dataclasses
from typing import Dict, List, Optional, Tuple
import torch
from v5.model.model import V5Model, V5Config
from v5.model.moe import MoEConfig, MoEFFN
from v5.model.init import upcycle_ffn_to_moe, split_dense_ffn

_DENSE_OF = {"shared_gate": "gate_proj", "shared_up": "up_proj", "shared_down": "down_proj"}   # the shared expert is a clone of the dense FFN: same source parameter
V4_DEPTH_MAP = [0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7]


def _on(new: V5Model, old: V5Model) -> V5Model:
    """The new model on the old model's device (a CUDA old model must not give a CPU new model: the upcycle would then mix devices). The dtype is NOT cast here:
    a copied tensor takes the dtype of the old tensor it came from (_copy_shared), and a tensor that exists only in the new model (router, id_gate) keeps the dtype
    its constructor gave it (a fp32 router stays fp32 in a bf16 body)."""
    return new.to(device=next(old.parameters()).device)


def _copy_shared(old: V5Model, new: V5Model, rename) -> Dict[str, str]:
    """Copy every new parameter / buffer whose source (rename(name) -> old name or None) exists with the same shape. Returns {new name: old name}."""
    osd = old.state_dict(); src = {}
    live = dict(new.named_parameters()); live.update(new.named_buffers())
    with torch.no_grad():
        for n, t in new.state_dict().items():
            o = rename(n)
            if o is not None and o in osd and tuple(osd[o].shape) == tuple(t.shape):
                if n in live:
                    if live[n].dtype != osd[o].dtype: live[n].data = live[n].data.to(osd[o].dtype)    # keep the old tensor's own dtype (an fp32 norm in a bf16 body)
                    live[n].data.copy_(osd[o])
                else:
                    t.copy_(osd[o])
                src[n] = o
    return src


def upcycle(old: V5Model, rows, lens, moe: MoEConfig, epsilon: float = 0.1, perturb_rel: float = 0.01, seed: int = 0) -> Tuple[V5Model, dict]:
    if old.cfg.ffn != "dense": raise ValueError("upcycle needs a dense model")
    width = old.blocks[0].mlp_block.sublayer.ffn.gate_proj.weight.shape[0]
    if width % moe.d_hidden: raise ValueError(f"the dense FFN width {width} is not a multiple of d_hidden {moe.d_hidden}")
    new = _on(V5Model(dataclasses.replace(old.cfg, ffn="moe", moe=moe), rows, lens), old)
    src = _copy_shared(old, new, lambda n: n)
    for i, (bo, bn) in enumerate(zip(old.blocks, new.blocks)):
        f = bo.mlp_block.sublayer.ffn; m = bn.mlp_block.sublayer.ffn
        upcycle_ffn_to_moe(m, f.gate_proj.weight, f.up_proj.weight, f.down_proj.weight, layer=i, epsilon=epsilon, perturb_rel=perturb_rel, seed=seed)
        with torch.no_grad():    # shared and routed weights take the dtype of the dense projection they come from; the router (new-only) keeps its own
            for w, dense_w in ((m.shared_gate.weight, f.gate_proj.weight), (m.W_gate, f.gate_proj.weight), (m.shared_up.weight, f.up_proj.weight), (m.W_up, f.up_proj.weight),
                               (m.shared_down.weight, f.down_proj.weight), (m.W_down, f.down_proj.weight)):
                w.data = w.data.to(dense_w.dtype)
    new_only = [n for n, _ in new.named_parameters() if n not in src]
    return new, {"kind": "upcycle", "copied": src, "new": new_only, "epsilon": epsilon, "perturb_rel": perturb_rel, "seed": seed}


def grow(old: V5Model, rows, lens, mapping: List[int] = V4_DEPTH_MAP, identity_gate: bool = False) -> Tuple[V5Model, dict]:
    L = len(old.blocks)
    if sorted(set(mapping)) != list(range(L)): raise ValueError("the mapping must use every old block")
    first = {}
    for k, j in enumerate(mapping): first.setdefault(j, k)
    copies = [k for k, j in enumerate(mapping) if first[j] != k]
    cfg = dataclasses.replace(old.cfg, pattern="".join(old.cfg.pattern[j] for j in mapping), kegram_layers=tuple(first[j] for j in old.cfg.kegram_layers),
                              depth_gate_layers=tuple(copies) if identity_gate else (),
                              kegram_scale_depth=old.cfg.kegram_scale_depth or len(old.cfg.pattern))     # KE-gram scale stays at the seed depth (harness X26)
    new = _on(V5Model(cfg, rows, lens), old)
    def rename(n):
        if n.startswith("blocks."):
            k, rest = n.split(".", 2)[1:]; return f"blocks.{mapping[int(k)]}.{rest}"
        return n
    src = _copy_shared(old, new, rename)
    new_names = [n for n, _ in new.named_parameters()]
    missing = [n for n in new_names if n not in src and not n.endswith(".id_gate")]
    if missing: raise RuntimeError(f"depth growth left parameters uncopied: {missing[:5]}")
    params = set(new_names)     # buffers (rope_inv_freq, router_bias) are copied with the model but are not optimizer parameters: they stay out of info["new"]
    copied_from_copy = {n: o for n, o in src.items() if n in params and n.startswith("blocks.") and int(n.split(".")[1]) in copies}
    return new, {"kind": "grow", "mapping": list(mapping), "copies": copies, "identity_gate": identity_gate, "copied": src,
                 "new": [n for n in new_names if n.endswith(".id_gate")] + list(copied_from_copy)}


def _opt_state_by_name(model, opts) -> Dict[str, dict]:
    ids = {id(p): n for n, p in model.named_parameters()}; out = {}
    for o in opts:
        for p, st in o.state.items():
            if id(p) in ids and st: out[ids[id(p)]] = st
    return out


def _owner_class_by_name(model, opts) -> Dict[str, type]:
    ids = {id(p): n for n, p in model.named_parameters()}; out = {}
    for o in opts:
        for g in o.param_groups:
            for p in g["params"]:
                if id(p) in ids: out[ids[id(p)]] = type(o)
    return out


@torch.no_grad()
def carry_optimizer(old_model, old_opts, new_model, new_opts, info: dict, mode: str = "copy") -> dict:
    """Puts the old optimizer state into the new optimizers by name. Parameters present in both stages (same name, not a depth COPY) keep their state; NEW parameters get
    a clone of their source's state with mode "copy" and nothing with "reset".
    A state is carried only when the NEW owner is the same optimizer class as the OLD owner (a Muon "buf" put into AdamW makes its next step() raise KeyError 'exp_avg');
    otherwise the parameter starts fresh and is counted in skipped_other_optimizer. Returns counts."""
    if mode not in ("copy", "reset"): raise ValueError("mode copy | reset")
    old = _opt_state_by_name(old_model, old_opts); old_cls = _owner_class_by_name(old_model, old_opts); pid = {n: p for n, p in new_model.named_parameters()}
    newset = set(info["new"]); carried = copied = unowned = routed_skipped = other_opt = 0
    clone = lambda st, f=None: {k: ((f(v) if f else v.clone()) if torch.is_tensor(v) and v.dim() > 0 else (v.clone() if torch.is_tensor(v) else v)) for k, v in st.items()}
    owner = {}
    for o in new_opts:
        for g in o.param_groups:
            for p in g["params"]: owner[id(p)] = o
    def put(n, st, src_cls):
        nonlocal unowned, other_opt
        p = pid[n]; o = owner.get(id(p))
        if o is None: unowned += 1; return False         # no new optimizer holds this parameter (frozen): nothing to carry
        if src_cls is not None and type(o) is not src_cls:
            other_opt += 1; return False                 # another optimizer owns it now (shape routing): its state keys differ (Muon "buf" vs AdamW "exp_avg"), so it starts fresh
        o.state[p] = st; return True
    for n, o in info["copied"].items():
        if n not in pid or o not in old: continue
        if n in newset:
            if mode == "copy": copied += put(n, clone(old[o]), old_cls.get(o))
        else:
            carried += put(n, clone(old[o]), old_cls.get(o))
    if info["kind"] == "upcycle" and mode == "copy":
        for i, (bo, bn) in enumerate(zip(old_model.blocks, new_model.blocks)):
            pre = f"blocks.{i}.mlp_block.sublayer.ffn."; f = bo.mlp_block.sublayer.ffn; m = bn.mlp_block.sublayer.ffn
            sg, su, sd = (old.get(pre + k + ".weight") for k in ("gate_proj", "up_proj", "down_proj"))
            if sg is None: continue
            for a, s_ in (("shared_gate", sg), ("shared_up", su), ("shared_down", sd)):
                copied += put(pre + a + ".weight", clone(s_), old_cls.get(pre + _DENSE_OF[a] + ".weight"))
            if "buf" not in sg: routed_skipped += 3      # the routed experts get no state unless the dense state is a "buf" (Muon-like)
            if "buf" in sg:
                n_split = f.gate_proj.weight.shape[0] // m.cfg.d_hidden
                halves = split_dense_ffn(sg["buf"].float(), su["buf"].float(), sd["buf"].float(), n_split)
                E = m.cfg.num_experts
                for k, j in (("W_gate", 0), ("W_up", 1), ("W_down", 2)):
                    buf = torch.stack([halves[e % n_split][j] * (info["epsilon"] if k == "W_down" else 1.0) for e in range(E)]).to(sg["buf"].dtype)
                    copied += put(pre + k, {"buf": buf}, old_cls.get(pre + "gate_proj.weight"))
    return {"mode": mode, "carried_unchanged": carried, "copied_to_new": copied, "new_params": len(newset), "routed_skipped": routed_skipped, "unowned": unowned, "skipped_other_optimizer": other_opt}
