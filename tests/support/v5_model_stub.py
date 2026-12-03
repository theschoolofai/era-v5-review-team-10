"""Stand-in for v5.model, only for the tests of v5/stage/transition.py. It has exactly the names and attributes that transition.py reads
(V5Model, V5Config, MoEConfig, MoEFFN, upcycle_ffn_to_moe, split_dense_ffn) and nothing else: no attention maths, no router, no loss.
It tests transition.py's own logic (name mapping, copying, optimizer carry), not the real model. install() does nothing if the real v5.model is importable."""
from __future__ import annotations

import dataclasses
import sys
import types
from typing import Optional

import torch
from torch import nn


@dataclasses.dataclass
class MoEConfig:
    num_experts: int = 4
    d_hidden: int = 8


@dataclasses.dataclass
class V5Config:
    ffn: str = "dense"
    moe: Optional[MoEConfig] = None
    pattern: str = "ABCDEFGH"
    kegram_layers: tuple = (0,)
    depth_gate_layers: tuple = ()
    kegram_scale_depth: int = 0
    d_model: int = 6
    d_ff: int = 16


class DenseFFN(nn.Module):
    def __init__(self, d, f):
        super().__init__()
        self.gate_proj, self.up_proj = nn.Linear(d, f, bias=False), nn.Linear(d, f, bias=False)
        self.down_proj = nn.Linear(f, d, bias=False)


class MoEFFN(nn.Module):
    def __init__(self, d, f, moe: MoEConfig):
        super().__init__()
        self.cfg = moe
        self.shared_gate, self.shared_up = nn.Linear(d, f, bias=False), nn.Linear(d, f, bias=False)
        self.shared_down = nn.Linear(f, d, bias=False)
        self.W_gate = nn.Parameter(torch.zeros(moe.num_experts, moe.d_hidden, d))
        self.W_up = nn.Parameter(torch.zeros(moe.num_experts, moe.d_hidden, d))
        self.W_down = nn.Parameter(torch.zeros(moe.num_experts, d, moe.d_hidden))
        self.router = nn.Linear(d, moe.num_experts, bias=False)          # new in the MoE: fp32 by construction, not copied from the dense model


class _Sub(nn.Module):
    def __init__(self, ffn):
        super().__init__(); self.ffn = ffn


class _Mlp(nn.Module):
    def __init__(self, ffn):
        super().__init__(); self.sublayer = _Sub(ffn)


class Block(nn.Module):
    def __init__(self, cfg: V5Config, idx: int):
        super().__init__()
        self.attn = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.register_buffer("rope_inv_freq", torch.arange(1, 4, dtype=torch.float32))      # a persistent buffer: copied with the model, not an optimizer parameter
        ffn = DenseFFN(cfg.d_model, cfg.d_ff) if cfg.ffn == "dense" else MoEFFN(cfg.d_model, cfg.d_ff, cfg.moe)
        self.mlp_block = _Mlp(ffn)
        if idx in cfg.depth_gate_layers:
            self.id_gate = nn.Parameter(torch.zeros(1))


class V5Model(nn.Module):
    def __init__(self, cfg: V5Config, rows=None, lens=None):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(10, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg, i) for i in range(len(cfg.pattern)))
        self.norm_f = nn.LayerNorm(cfg.d_model)


def split_dense_ffn(g, u, d, n):
    h = g.shape[0] // n
    return [(g[i * h:(i + 1) * h], u[i * h:(i + 1) * h], d[:, i * h:(i + 1) * h]) for i in range(n)]


@torch.no_grad()
def upcycle_ffn_to_moe(m, gw, uw, dw, layer, epsilon, perturb_rel, seed):
    m.shared_gate.weight.copy_(gw); m.shared_up.weight.copy_(uw); m.shared_down.weight.copy_(dw)
    n = gw.shape[0] // m.cfg.d_hidden
    halves = split_dense_ffn(gw, uw, dw, n)
    for e in range(m.cfg.num_experts):
        g, u, d = halves[e % n]
        m.W_gate[e].copy_(g); m.W_up[e].copy_(u); m.W_down[e].copy_(d * epsilon)


def install() -> str:
    try:
        import v5.model.model  # noqa: F401
        return "real"
    except ModuleNotFoundError:
        pass
    import v5
    pkg = types.ModuleType("v5.model"); pkg.__path__ = []
    mods = {"v5.model.model": {"V5Model": V5Model, "V5Config": V5Config}, "v5.model.moe": {"MoEConfig": MoEConfig, "MoEFFN": MoEFFN},
            "v5.model.init": {"upcycle_ffn_to_moe": upcycle_ffn_to_moe, "split_dense_ffn": split_dense_ffn}}
    sys.modules["v5.model"] = pkg; v5.model = pkg
    for name, attrs in mods.items():
        m = types.ModuleType(name); m.__dict__.update(attrs); sys.modules[name] = m; setattr(pkg, name.rsplit(".", 1)[1], m)
    return "stub"
