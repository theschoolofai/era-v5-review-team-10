"""Stage transitions for v5prod (the lead 30 Nov): dense -> MoE upcycle (D02) and depth growth (V4 mapping), as an OFFLINE world-1 step between two runs.
[v5prod/v5/stage/transition.py] New file; the harness copy's X26 growth (ke2gram_mhar patch_x26_grow.py) is the reference for the optimizer-state flag.

A TRANSITION = restore the old stage's checkpoint into a plain world-1 model (an EP / ZeRO checkpoint restores there: X38 gate R1), convert the model, carry the optimizer
state by parameter name (flag "copy" | "reset" for the NEW parameters, X26 arms; parameters that exist in both stages always keep their state), save a NEW stage checkpoint
(model, optimizer, trainer state: step, loader position, LR peaks, Memory Stream carry), and resume from it at any world size and layout (EP, ZeRO, the checkpoint view).
UPCYCLE (D02, decided): every dense SwiGLU FFN -> MoEFFN via v5.model.init.upcycle_ffn_to_moe (fine-grained A/B halves, perturbation seeded by (seed, layer, expert), routed
W_down x epsilon, shared expert = full clone). CE is unchanged exactly at epsilon 0 (gated); at epsilon 0.1 the routed branch adds an O(epsilon) term (reported). The MTP block
stays dense (decided). Router: fresh init (moe.py). Optimizer "copy": shared expert <- the dense FFN's state; routed expert e <- its half's state (W_down state x epsilon; AdamW exp_avg_sq x epsilon^2).
DEPTH (decided mapping V4 5B->9B: [0..7, 0..3, 0..7]): new block k is a deep copy of old block mapping[k]; the FIRST occurrence of each old block is the original, the others
are COPIES. KE-gram stays on the original only, with its scale 1/sqrt(2 N) kept at the seed depth (V5Config.kegram_scale_depth; the harness X26 growth did the same). identity_gate=True (arm (a), default off) gives the copies a zero-init gate on the block delta (V5Config.depth_gate_layers):
exact in the plain stacks; in the midpoint stacks not exact (zero delta averages the state pair), reported. Optimizer "copy": copies <- clone of the source block's state."""
from __future__ import annotations

import copy
import dataclasses
import math
from typing import Dict, List, Optional, Tuple

import torch
from v5.model.init import split_dense_ffn, upcycle_ffn_to_moe
from v5.model.model import V5Config, V5Model
from v5.model.moe import MoEConfig, MoEFFN

V4_DEPTH_MAP = [0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7]


def _model_device(model: torch.nn.Module) -> torch.device:
    for p in model.parameters():
        return p.device
    for b in model.buffers():
        return b.device
    return torch.device("cpu")


def _set_tensor_dtype_and_device(model: torch.nn.Module, name: str, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    parts = name.split(".")
    mod = model
    for attr in parts[:-1]:
        mod = getattr(mod, attr)
    leaf = parts[-1]
    if leaf in mod._parameters and mod._parameters[leaf] is not None:
        p = mod._parameters[leaf]
        if p.dtype != dtype or p.device != device:
            p.data = p.data.to(device=device, dtype=dtype)
        return p
    if leaf in mod._buffers and mod._buffers[leaf] is not None:
        b = mod._buffers[leaf]
        if b.dtype != dtype or b.device != device:
            mod._buffers[leaf] = b.to(device=device, dtype=dtype)
        return mod._buffers[leaf]
    return model.state_dict()[name]


def _copy_shared(old: V5Model, new: V5Model, rename) -> Dict[str, str]:
    """Copy every new parameter / buffer whose source (rename(name) -> old name or None) exists with the same shape.
    Preserves each source tensor's dtype and device instead of casting the whole model to a single dtype. Returns {new name: old name}."""
    osd = old.state_dict()
    src = {}
    with torch.no_grad():
        for n, t in new.state_dict().items():
            o = rename(n)
            if o is not None and o in osd and tuple(osd[o].shape) == tuple(t.shape):
                src_t = osd[o]
                dst_t = _set_tensor_dtype_and_device(new, n, src_t.device, src_t.dtype)
                dst_t.copy_(src_t)
                src[n] = o
    return src


def upcycle(old: V5Model, rows, lens, moe: MoEConfig, epsilon: float = 0.1, perturb_rel: float = 0.01, seed: int = 0) -> Tuple[V5Model, dict]:
    if old.cfg.ffn != "dense":
        raise ValueError("upcycle needs a dense model")
    if not old.blocks:
        raise ValueError("upcycle requires at least one dense block")
    if moe.d_hidden <= 0:
        raise ValueError(f"moe.d_hidden must be positive, got {moe.d_hidden!r}")
    for i, bo in enumerate(old.blocks):
        width = bo.mlp_block.sublayer.ffn.gate_proj.weight.shape[0]
        if width % moe.d_hidden != 0:
            raise ValueError(f"block {i} dense FFN width {width} is not divisible by moe.d_hidden {moe.d_hidden}")
    if not math.isfinite(epsilon) or epsilon < 0.0:
        raise ValueError(f"epsilon must be finite and >= 0, got {epsilon!r}")
    if not math.isfinite(perturb_rel) or perturb_rel < 0.0:
        raise ValueError(f"perturb_rel must be finite and >= 0, got {perturb_rel!r}")
    dev = _model_device(old)
    new = V5Model(dataclasses.replace(old.cfg, ffn="moe", moe=moe), rows, lens).to(device=dev)
    if len(old.blocks) != len(new.blocks):
        raise RuntimeError(f"upcycle block count mismatch: old={len(old.blocks)} new={len(new.blocks)}")
    src = _copy_shared(old, new, lambda n: n)
    ffn_prefixes = tuple(f"blocks.{i}.mlp_block.sublayer.ffn." for i in range(len(new.blocks)))
    missing_non_ffn = [n for n, _ in new.named_parameters() if n not in src and not n.startswith(ffn_prefixes)]
    if missing_non_ffn:
        raise RuntimeError(f"upcycle left non-FFN parameters uncopied: {missing_non_ffn[:5]}")
    for i, (bo, bn) in enumerate(zip(old.blocks, new.blocks)):
        f = bo.mlp_block.sublayer.ffn
        m = bn.mlp_block.sublayer.ffn
        for projection in ("gate", "up", "down"):
            source = getattr(f, f"{projection}_proj").weight
            shared = getattr(m, f"shared_{projection}", None)
            for p in (getattr(m, f"W_{projection}", None), getattr(shared, "weight", None)):
                if isinstance(p, torch.nn.Parameter) and (p.dtype != source.dtype or p.device != source.device):
                    p.data = p.data.to(device=source.device, dtype=source.dtype)
        upcycle_ffn_to_moe(m, f.gate_proj.weight, f.up_proj.weight, f.down_proj.weight, layer=i, epsilon=epsilon, perturb_rel=perturb_rel, seed=seed)
    new_only = [n for n, _ in new.named_parameters() if n not in src]
    return new, {"kind": "upcycle", "copied": src, "new": new_only, "epsilon": epsilon, "perturb_rel": perturb_rel, "seed": seed}


def grow(old: V5Model, rows, lens, mapping: List[int] = V4_DEPTH_MAP, identity_gate: bool = False) -> Tuple[V5Model, dict]:
    L = len(old.blocks)
    if L == 0 or not mapping:
        raise ValueError("grow requires at least one old block and a non-empty mapping")
    if len(old.cfg.pattern) != L:
        raise ValueError(f"old.cfg.pattern length {len(old.cfg.pattern)} != len(old.blocks) {L}")
    if sorted(set(mapping)) != list(range(L)):
        raise ValueError("the mapping must use every old block")
    first = {}
    for k, j in enumerate(mapping):
        first.setdefault(j, k)
    copies = [k for k, j in enumerate(mapping) if first[j] != k]
    cfg = dataclasses.replace(
        old.cfg,
        pattern="".join(old.cfg.pattern[j] for j in mapping),
        kegram_layers=tuple(first[j] for j in old.cfg.kegram_layers),
        depth_gate_layers=tuple(copies) if identity_gate else (),
        kegram_scale_depth=old.cfg.kegram_scale_depth or len(old.cfg.pattern),  # KE-gram scale stays at the seed depth (harness X26)
    )
    dev = _model_device(old)
    new = V5Model(cfg, rows, lens).to(device=dev)

    def rename(n):
        if n.startswith("blocks."):
            k, rest = n.split(".", 2)[1:]
            return f"blocks.{mapping[int(k)]}.{rest}"
        return n

    src = _copy_shared(old, new, rename)
    new_names = [n for n, _ in new.named_parameters()]
    missing = [n for n in new_names if n not in src and not n.endswith(".id_gate")]
    if missing:
        raise RuntimeError(f"depth growth left parameters uncopied: {missing[:5]}")
    copied_from_copy = [
        n for n in new_names
        if n in src and n.startswith("blocks.") and int(n.split(".")[1]) in copies
    ]
    new_only = [n for n in new_names if n.endswith(".id_gate")] + copied_from_copy
    return new, {
        "kind": "grow",
        "mapping": list(mapping),
        "copies": copies,
        "identity_gate": identity_gate,
        "copied": src,
        "new": new_only,
    }


def _opt_state_by_name(model, opts) -> Tuple[Dict[str, dict], Dict[str, type]]:
    ids = {id(p): n for n, p in model.named_parameters()}
    out = {}
    classes = {}
    for o in opts:
        for p, st in o.state.items():
            if id(p) in ids and st:
                name = ids[id(p)]
                out[name] = st
                classes[name] = type(o)
    return out, classes


def _clone_state(st: dict) -> dict:
    return {
        k: (v.clone() if torch.is_tensor(v) else copy.deepcopy(v))
        for k, v in st.items()
    }


def _stack_expert_tensor(halves, idx_j: int, n_split: int, num_experts: int, scale: float, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    unique = torch.stack([halves[s][idx_j] for s in range(n_split)], dim=0)
    if scale != 1.0:
        unique = unique * scale
    unique = unique.to(device=device, dtype=dtype)
    if num_experts == n_split:
        return unique.contiguous()
    gather_idx = torch.arange(num_experts, device=device) % n_split
    return unique.index_select(0, gather_idx).contiguous()


@torch.no_grad()
def carry_optimizer(old_model, old_opts, new_model, new_opts, info: dict, mode: str = "copy") -> dict:
    """Puts the old optimizer state into the new optimizers by name. Parameters present in both stages (same name, not a depth COPY) keep their state; NEW parameters get
    a clone of their source's state with mode "copy" and are cleared with "reset". State is carried only between optimizers of the same class. Returns counts."""
    if mode not in ("copy", "reset"):
        raise ValueError("mode copy | reset")
    old, old_cls_by_name = _opt_state_by_name(old_model, old_opts)
    pid = {n: p for n, p in new_model.named_parameters()}
    newset = set(info["new"])
    carried = copied = skipped_unowned = skipped_other_optimizer = 0
    owner = {}
    for o in new_opts:
        for g in o.param_groups:
            for p in g["params"]:
                owner[id(p)] = o

    def destination(n: str, source: str):
        nonlocal skipped_unowned, skipped_other_optimizer
        p = pid.get(n)
        new_opt = owner.get(id(p))
        if new_opt is None:
            skipped_unowned += 1
            return None
        if type(new_opt) is not old_cls_by_name[source]:
            skipped_other_optimizer += 1
            return None
        return new_opt.state, p

    if mode == "reset":
        for n in newset:
            p = pid.get(n)
            if p is not None and id(p) in owner:
                owner[id(p)].state.pop(p, None)

    for n, o in info["copied"].items():
        if n not in pid or o not in old or (n in newset and mode == "reset"):
            continue
        dest = destination(n, o)
        if dest is not None:
            state, param = dest
            state[param] = _clone_state(old[o])
            if n in newset:
                copied += 1
            else:
                carried += 1

    if info["kind"] == "upcycle" and mode == "copy":
        eps = float(info["epsilon"])
        for i, (bo, bn) in enumerate(zip(old_model.blocks, new_model.blocks)):
            pre = f"blocks.{i}.mlp_block.sublayer.ffn."
            f = bo.mlp_block.sublayer.ffn
            m = bn.mlp_block.sublayer.ffn
            projections = ("gate", "up", "down")
            sources = tuple(f"{pre}{k}_proj.weight" for k in projections)
            sg, su, sd = (old.get(source) for source in sources)
            if sg is None or su is None or sd is None:
                continue
            for projection, source in zip(projections, sources):
                dest = destination(f"{pre}shared_{projection}.weight", source)
                if dest is not None:
                    state, param = dest
                    state[param] = _clone_state(old[source])
                    copied += 1
            if m.cfg.d_hidden <= 0 or f.gate_proj.weight.shape[0] % m.cfg.d_hidden != 0:
                raise ValueError(
                    f"dense gate_proj rows {f.gate_proj.weight.shape[0]} not divisible by moe d_hidden {m.cfg.d_hidden}"
                )
            n_split = f.gate_proj.weight.shape[0] // m.cfg.d_hidden
            E = m.cfg.num_experts

            dense_states = (sg, su, sd)
            if all("buf" in st for st in dense_states):
                moment_scales = {"buf": eps}
            elif all("exp_avg" in st and "exp_avg_sq" in st for st in dense_states):
                moment_scales = {"exp_avg": eps, "exp_avg_sq": eps * eps}
                if all("max_exp_avg_sq" in st for st in dense_states):
                    moment_scales["max_exp_avg_sq"] = eps * eps
            else:
                continue

            halves = None
            for j, (projection, source) in enumerate(zip(projections, sources)):
                dest = destination(f"{pre}W_{projection}", source)
                if dest is None:
                    continue
                if halves is None:
                    halves = {
                        key: split_dense_ffn(sg[key].float(), su[key].float(), sd[key].float(), n_split)
                        for key in moment_scales
                    }
                state, param = dest
                src_state = old[source]
                st = _clone_state({k: v for k, v in src_state.items() if k not in moment_scales})
                for key, scale in moment_scales.items():
                    st[key] = _stack_expert_tensor(
                        halves[key], j, n_split, E, scale if projection == "down" else 1.0,
                        src_state[key].dtype, param.device,
                    )
                state[param] = st
                copied += 1

    return {
        "mode": mode,
        "carried_unchanged": carried,
        "copied_to_new": copied,
        "new_params": len(newset),
        "skipped_unowned": skipped_unowned,
        "skipped_other_optimizer": skipped_other_optimizer,
    }
