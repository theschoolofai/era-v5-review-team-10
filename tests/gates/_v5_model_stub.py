"""Stand-ins for v5.model (not in this repository) so v5/stage/transition.py can be imported and tested on CPU.
Only the attributes transition.py touches are modelled: blocks[i].mlp_block.sublayer.ffn, cfg fields, a dense
SwiGLU FFN (gate/up/down_proj) and an MoE FFN with shared_* and stacked W_* parameters. Not the real V5 model."""
import dataclasses, sys, types
from typing import Optional, Tuple
import torch
from torch import nn


@dataclasses.dataclass
class MoEConfig:
    num_experts: int = 4
    d_hidden: int = 8


@dataclasses.dataclass
class V5Config:
    d_model: int = 8
    d_ff: int = 16
    pattern: str = "AAAA"
    ffn: str = "dense"
    moe: Optional[MoEConfig] = None
    kegram_layers: Tuple[int, ...] = (0,)
    kegram_scale_depth: int = 0
    depth_gate_layers: Tuple[int, ...] = ()


class DenseFFN(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gate_proj = nn.Linear(c.d_model, c.d_ff, bias=False)
        self.up_proj = nn.Linear(c.d_model, c.d_ff, bias=False)
        self.down_proj = nn.Linear(c.d_ff, c.d_model, bias=False)


class MoEFFN(nn.Module):
    def __init__(self, c):
        super().__init__()
        m = c.moe; self.cfg = m
        self.router = nn.Linear(c.d_model, m.num_experts, bias=False)
        self.shared_gate = nn.Linear(c.d_model, c.d_ff, bias=False)
        self.shared_up = nn.Linear(c.d_model, c.d_ff, bias=False)
        self.shared_down = nn.Linear(c.d_ff, c.d_model, bias=False)
        self.W_gate = nn.Parameter(torch.zeros(m.num_experts, m.d_hidden, c.d_model))
        self.W_up = nn.Parameter(torch.zeros(m.num_experts, m.d_hidden, c.d_model))
        self.W_down = nn.Parameter(torch.zeros(m.num_experts, c.d_model, m.d_hidden))


class Block(nn.Module):
    def __init__(self, c, k):
        super().__init__()
        self.norm = nn.LayerNorm(c.d_model)
        self.attn = nn.Linear(c.d_model, c.d_model, bias=False)
        ffn = MoEFFN(c) if c.ffn == "moe" else DenseFFN(c)
        self.mlp_block = nn.Module(); self.mlp_block.sublayer = nn.Module(); self.mlp_block.sublayer.ffn = ffn
        if k in c.depth_gate_layers:
            self.id_gate = nn.Parameter(torch.zeros(1))


class V5Model(nn.Module):
    def __init__(self, cfg, rows=None, lens=None):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.blocks = nn.ModuleList([Block(cfg, k) for k in range(len(cfg.pattern))])



def split_dense_ffn(g, u, d, n):
    gs, us, ds = g.chunk(n, 0), u.chunk(n, 0), d.chunk(n, 1)
    return [(gs[i], us[i], ds[i]) for i in range(n)]


def upcycle_ffn_to_moe(m, g, u, d, layer, epsilon, perturb_rel, seed):
    with torch.no_grad():
        m.shared_gate.weight.copy_(g); m.shared_up.weight.copy_(u); m.shared_down.weight.copy_(d)
        halves = split_dense_ffn(g, u, d, g.shape[0] // m.cfg.d_hidden)
        for e in range(m.cfg.num_experts):
            hg, hu, hd = halves[e % len(halves)]
            m.W_gate[e].copy_(hg); m.W_up[e].copy_(hu); m.W_down[e].copy_(hd * epsilon)


def install():
    """Register the stand-ins as v5.model, v5.model.model, v5.model.moe and v5.model.init."""
    pkg = types.ModuleType("v5.model"); pkg.__path__ = []
    mm = types.ModuleType("v5.model.model"); mm.V5Model, mm.V5Config = V5Model, V5Config
    mo = types.ModuleType("v5.model.moe"); mo.MoEConfig, mo.MoEFFN = MoEConfig, MoEFFN
    mi = types.ModuleType("v5.model.init"); mi.upcycle_ffn_to_moe, mi.split_dense_ffn = upcycle_ffn_to_moe, split_dense_ffn
    sys.modules.update({"v5.model": pkg, "v5.model.model": mm, "v5.model.moe": mo, "v5.model.init": mi})
