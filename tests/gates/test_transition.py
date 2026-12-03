"""Gate for v5/stage/transition.py (upcycle, grow, carry_optimizer, dtype preservation, frozen-param consumer contract).
CPU-only standalone test using minimal stand-in v5.model stubs so it runs inside this review repo with zero external pretraining imports.
Run: PYTHONPATH=. python -m pytest -q tests/gates/test_transition.py
"""
from __future__ import annotations

import dataclasses
import importlib
import os
import sys
import types
from typing import Tuple

import pytest
import torch
import torch.nn as nn

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


@dataclasses.dataclass
class StubMoEConfig:
    num_experts: int = 4
    d_hidden: int = 8


@dataclasses.dataclass
class StubV5Config:
    d_model: int = 16
    d_ffn: int = 16
    vocab: int = 32
    ffn: str = "dense"
    moe: StubMoEConfig | None = None
    pattern: str = "MMMM"
    kegram_layers: Tuple[int, ...] = (0, 2)
    depth_gate_layers: Tuple[int, ...] = ()
    kegram_scale_depth: int | None = None


class StubDenseFFN(nn.Module):
    def __init__(self, d_model: int, d_ffn: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ffn, bias=False)
        self.up_proj = nn.Linear(d_model, d_ffn, bias=False)
        self.down_proj = nn.Linear(d_ffn, d_model, bias=False)


class StubMoEFFN(nn.Module):
    def __init__(self, d_model: int, d_ffn: int, cfg: StubMoEConfig):
        super().__init__()
        self.cfg = cfg
        self.router = nn.Linear(d_model, cfg.num_experts, bias=False)  # FP32 by contract
        self.register_buffer("router_bias", torch.zeros(cfg.num_experts, dtype=torch.float32))
        self.shared_gate = nn.Linear(d_model, d_ffn, bias=False)
        self.shared_up = nn.Linear(d_model, d_ffn, bias=False)
        self.shared_down = nn.Linear(d_ffn, d_model, bias=False)
        self.W_gate = nn.Parameter(torch.empty(cfg.num_experts, cfg.d_hidden, d_model))
        self.W_up = nn.Parameter(torch.empty(cfg.num_experts, cfg.d_hidden, d_model))
        self.W_down = nn.Parameter(torch.empty(cfg.num_experts, d_model, cfg.d_hidden))
        nn.init.normal_(self.W_gate, std=0.02)
        nn.init.normal_(self.W_up, std=0.02)
        nn.init.normal_(self.W_down, std=0.02)


class StubSublayer(nn.Module):
    def __init__(self, ffn: nn.Module):
        super().__init__()
        self.ffn = ffn


class StubMLPBlock(nn.Module):
    def __init__(self, ffn: nn.Module):
        super().__init__()
        self.sublayer = StubSublayer(ffn)


class StubBlock(nn.Module):
    def __init__(self, cfg: StubV5Config, has_kegram: bool, has_id_gate: bool):
        super().__init__()
        self.norm = nn.LayerNorm(cfg.d_model)  # FP32 by contract
        self.attn_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.register_buffer("rope_inv_freq", torch.linspace(0.1, 1.0, cfg.d_model // 2, dtype=torch.float32))
        ffn = StubDenseFFN(cfg.d_model, cfg.d_ffn) if cfg.ffn == "dense" else StubMoEFFN(cfg.d_model, cfg.d_ffn, cfg.moe)
        self.mlp_block = StubMLPBlock(ffn)
        if has_kegram:
            self.kegram = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        if has_id_gate:
            self.id_gate = nn.Parameter(torch.zeros(1, dtype=torch.float32))


class StubV5Model(nn.Module):
    def __init__(self, cfg: StubV5Config, rows=None, lens=None):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab, cfg.d_model)
        self.blocks = nn.ModuleList(
            [StubBlock(cfg, has_kegram=(i in cfg.kegram_layers), has_id_gate=(i in cfg.depth_gate_layers)) for i in range(len(cfg.pattern))]
        )
        self.head = nn.Linear(cfg.d_model, cfg.vocab, bias=False)


def stub_split_dense_ffn(g: torch.Tensor, u: torch.Tensor, d: torch.Tensor, n_split: int):
    g_chunks = g.chunk(n_split, dim=0)
    u_chunks = u.chunk(n_split, dim=0)
    d_chunks = d.chunk(n_split, dim=1)
    return [(g_chunks[i], u_chunks[i], d_chunks[i]) for i in range(n_split)]


@torch.no_grad()
def stub_upcycle_ffn_to_moe(m: StubMoEFFN, wg, wu, wd, layer: int, epsilon: float, perturb_rel: float, seed: int):
    m.shared_gate.weight.copy_(wg)
    m.shared_up.weight.copy_(wu)
    m.shared_down.weight.copy_(wd)
    n_split = wg.shape[0] // m.cfg.d_hidden
    halves = stub_split_dense_ffn(wg.float(), wu.float(), wd.float(), n_split)
    for e in range(m.cfg.num_experts):
        hg, hu, hd = halves[e % n_split]
        m.W_gate[e].copy_(hg.to(m.W_gate.dtype))
        m.W_up[e].copy_(hu.to(m.W_up.dtype))
        m.W_down[e].copy_((hd * epsilon).to(m.W_down.dtype))


def _load_transition():
    saved = {k: sys.modules.get(k) for k in ("v5.model", "v5.model.model", "v5.model.moe", "v5.model.init", "v5.stage.transition")}
    mod_pkg = types.ModuleType("v5.model")
    mod_model = types.ModuleType("v5.model.model")
    mod_model.V5Model = StubV5Model
    mod_model.V5Config = StubV5Config
    mod_moe = types.ModuleType("v5.model.moe")
    mod_moe.MoEConfig = StubMoEConfig
    mod_moe.MoEFFN = StubMoEFFN
    mod_init = types.ModuleType("v5.model.init")
    mod_init.upcycle_ffn_to_moe = stub_upcycle_ffn_to_moe
    mod_init.split_dense_ffn = stub_split_dense_ffn
    sys.modules["v5.model"] = mod_pkg
    sys.modules["v5.model.model"] = mod_model
    sys.modules["v5.model.moe"] = mod_moe
    sys.modules["v5.model.init"] = mod_init
    sys.modules.pop("v5.stage.transition", None)
    try:
        return importlib.import_module("v5.stage.transition")
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


T = _load_transition()


def _make_mixed_precision_model(cfg: StubV5Config) -> StubV5Model:
    """Mimics V5 mixed precision: BF16 linear weights, FP32 norms / routers / router_bias / rope / head."""
    torch.manual_seed(0)
    m = StubV5Model(cfg)
    with torch.no_grad():
        m.embed.weight.data = m.embed.weight.data.to(torch.bfloat16)
        for b in m.blocks:
            b.attn_proj.weight.data = b.attn_proj.weight.data.to(torch.bfloat16)
            ffn = b.mlp_block.sublayer.ffn
            if isinstance(ffn, StubDenseFFN):
                for name in ("gate_proj", "up_proj", "down_proj"):
                    getattr(ffn, name).weight.data = getattr(ffn, name).weight.data.to(torch.bfloat16)
            else:
                for name in ("shared_gate", "shared_up", "shared_down"):
                    getattr(ffn, name).weight.data = getattr(ffn, name).weight.data.to(torch.bfloat16)
                ffn.W_gate.data = ffn.W_gate.data.to(torch.bfloat16)
                ffn.W_up.data = ffn.W_up.data.to(torch.bfloat16)
                ffn.W_down.data = ffn.W_down.data.to(torch.bfloat16)
                ffn.router_bias.copy_(torch.tensor([1.0001234, -0.5000456, 0.2500789, -0.7500321], dtype=torch.float32))
    return m


def test_upcycle_preserves_mixed_precision_and_validates_args():
    old = _make_mixed_precision_model(StubV5Config(ffn="dense", pattern="MM", kegram_layers=(0,)))
    dense_ffn = old.blocks[0].mlp_block.sublayer.ffn
    dense_ffn.up_proj.float()
    moe_cfg = StubMoEConfig(num_experts=4, d_hidden=8)

    new, info = T.upcycle(old, None, None, moe_cfg, epsilon=0.1, perturb_rel=0.0, seed=42)
    assert info["kind"] == "upcycle"
    # Mixed precision preserved: BF16 weights stay BF16, FP32 norms/head/router/router_bias/rope stay FP32!
    assert new.embed.weight.dtype == torch.bfloat16
    assert new.blocks[0].attn_proj.weight.dtype == torch.bfloat16
    assert new.blocks[0].norm.weight.dtype == torch.float32
    assert new.head.weight.dtype == torch.float32
    assert new.blocks[0].mlp_block.sublayer.ffn.router.weight.dtype == torch.float32
    assert new.blocks[0].mlp_block.sublayer.ffn.router_bias.dtype == torch.float32
    moe_ffn = new.blocks[0].mlp_block.sublayer.ffn
    assert moe_ffn.W_gate.dtype == torch.bfloat16
    assert moe_ffn.W_up.dtype == torch.float32
    assert moe_ffn.shared_up.weight.dtype == torch.float32
    assert torch.equal(moe_ffn.shared_up.weight, dense_ffn.up_proj.weight)

    with pytest.raises(ValueError, match="dense"):
        T.upcycle(new, None, None, moe_cfg)
    with pytest.raises(ValueError, match="epsilon"):
        T.upcycle(old, None, None, moe_cfg, epsilon=-0.1)
    with pytest.raises(ValueError, match="perturb_rel"):
        T.upcycle(old, None, None, moe_cfg, perturb_rel=float("nan"))


def test_grow_edges_empty_length_one_largest_id_dtype_and_no_buffer_overcount():
    # Empty mapping / zero blocks rejected
    empty_model = StubV5Model(StubV5Config(pattern="", kegram_layers=()))
    with pytest.raises(ValueError):
        T.grow(empty_model, None, None, mapping=[])

    # Length-one model
    one = _make_mixed_precision_model(StubV5Config(ffn="moe", moe=StubMoEConfig(), pattern="M", kegram_layers=(0,)))
    g1, info1 = T.grow(one, None, None, mapping=[0], identity_gate=True)
    assert len(g1.blocks) == 1 and info1["copies"] == [] and info1["new"] == []

    # Out-of-range / largest-id validation
    two = _make_mixed_precision_model(StubV5Config(ffn="moe", moe=StubMoEConfig(), pattern="MM", kegram_layers=(0,)))
    with pytest.raises(ValueError):
        T.grow(two, None, None, mapping=[0, 2])
    with pytest.raises(ValueError):
        T.grow(two, None, None, mapping=[0, 0])

    # Normal depth growth with identity_gate=True: preserves FP32 router_bias & norms & id_gate, and info["new"] has params ONLY (no buffers)
    grown, info = T.grow(two, None, None, mapping=[0, 1, 0], identity_gate=True)
    assert info["copies"] == [2]
    assert grown.blocks[2].mlp_block.sublayer.ffn.router_bias.dtype == torch.float32
    assert torch.equal(grown.blocks[2].mlp_block.sublayer.ffn.router_bias, two.blocks[0].mlp_block.sublayer.ffn.router_bias)
    assert grown.blocks[2].id_gate.dtype == torch.float32
    assert grown.blocks[2].norm.weight.dtype == torch.float32
    assert grown.blocks[2].attn_proj.weight.dtype == torch.bfloat16

    param_names = {n for n, _ in grown.named_parameters()}
    assert set(info["new"]).issubset(param_names)  # NO buffers (rope_inv_freq / router_bias) in info["new"]!
    assert "blocks.2.id_gate" in info["new"]


def test_carry_optimizer_muon_fp32_buffer_dtype_adamw_reset_and_frozen_consumer():
    old = _make_mixed_precision_model(StubV5Config(ffn="dense", pattern="M", kegram_layers=(0,)))
    moe_cfg = StubMoEConfig(num_experts=4, d_hidden=8)
    new, info = T.upcycle(old, None, None, moe_cfg, epsilon=0.1, perturb_rel=0.0)

    # 1. Muon FP32 momentum buffer on BF16 weights must STAY FP32 (NOT demoted to BF16!) + frozen router skipped cleanly
    old_opt = torch.optim.SGD(list(old.parameters()), lr=1e-2)
    for n, p in old.named_parameters():
        if "mlp_block" in n:
            old_opt.state[p] = {"buf": torch.full_like(p, 0.1234567, dtype=torch.float32), "tag": ["keep"]}
        else:
            old_opt.state[p] = {"step": 5, "buf": torch.ones_like(p, dtype=torch.float32)}

    # Freeze router + embed as a Team 10 post-training consumer would (omit them from new_opt!)
    trainable = [p for n, p in new.named_parameters() if "router" not in n and n != "embed.weight"]
    new_opt = torch.optim.SGD(trainable, lr=1e-2)

    res = T.carry_optimizer(old, [old_opt], new, [new_opt], info, mode="copy")
    assert res["skipped_unowned"] >= 1  # embed.weight skipped without KeyError!
    m = new.blocks[0].mlp_block.sublayer.ffn
    assert new_opt.state[m.W_gate]["buf"].dtype == torch.float32
    assert new_opt.state[m.W_down]["buf"].dtype == torch.float32
    assert torch.allclose(new_opt.state[m.W_down]["buf"], torch.full_like(m.W_down, 0.01234567, dtype=torch.float32), atol=1e-6)
    # Deep-copy isolation of mutable metadata
    new_opt.state[m.shared_gate.weight]["tag"].append("mut")
    assert old_opt.state[old.blocks[0].mlp_block.sublayer.ffn.gate_proj.weight]["tag"] == ["keep"]

    # 2. mode="reset" clears pre-existing stale state on new params
    res_reset = T.carry_optimizer(old, [old_opt], new, [new_opt], info, mode="reset")
    assert res_reset["copied_to_new"] == 0
    assert m.W_gate not in new_opt.state and m.shared_gate.weight not in new_opt.state

    # 3. AdamW state (exp_avg, exp_avg_sq, step) splits cleanly onto routed experts with epsilon and epsilon^2 scaling
    old_adam = torch.optim.AdamW(list(old.parameters()), lr=1e-3, amsgrad=True)
    for n, p in old.named_parameters():
        old_adam.state[p] = {
            "step": torch.tensor(10.0),
            "exp_avg": torch.full_like(p, 2.0, dtype=torch.float32),
            "exp_avg_sq": torch.full_like(p, 4.0, dtype=torch.float32),
            "max_exp_avg_sq": torch.full_like(p, 8.0, dtype=torch.float32),
        }
    new_adam = torch.optim.AdamW(trainable, lr=1e-3, amsgrad=True)
    T.carry_optimizer(old, [old_adam], new, [new_adam], info, mode="copy")
    assert torch.allclose(new_adam.state[m.W_down]["exp_avg"], torch.full_like(m.W_down, 0.2, dtype=torch.float32))
    assert torch.allclose(new_adam.state[m.W_down]["exp_avg_sq"], torch.full_like(m.W_down, 0.04, dtype=torch.float32))
    assert new_adam.state[m.W_down]["max_exp_avg_sq"].shape == m.W_down.shape
    assert torch.allclose(new_adam.state[m.W_down]["max_exp_avg_sq"], torch.full_like(m.W_down, 0.08, dtype=torch.float32))
    assert new_adam.state[m.W_down]["step"].item() == 10.0


def test_carry_optimizer_skips_muon_state_for_adamw_routed_experts():
    class StubMuon(torch.optim.Optimizer):
        """Owns the dense FFN and supplies the V5 Muon buffer schema."""

    old = StubV5Model(StubV5Config(pattern="M", kegram_layers=()))
    dense_ffn = old.blocks[0].mlp_block.sublayer.ffn
    old_muon = StubMuon(dense_ffn.parameters(), {})
    for p in dense_ffn.parameters():
        old_muon.state[p] = {"buf": torch.ones_like(p)}

    new, info = T.upcycle(old, None, None, StubMoEConfig())
    moe_ffn = new.blocks[0].mlp_block.sublayer.ffn
    shared = [moe_ffn.shared_gate.weight, moe_ffn.shared_up.weight, moe_ffn.shared_down.weight]
    routed = [moe_ffn.W_gate, moe_ffn.W_up, moe_ffn.W_down]
    new_muon = StubMuon(shared, {})
    new_adamw = torch.optim.AdamW(routed)

    result = T.carry_optimizer(old, [old_muon], new, [new_muon, new_adamw], info)
    for p in routed:
        p.grad = torch.ones_like(p)
    new_adamw.step()

    assert result["skipped_other_optimizer"] == len(routed)
    assert result["copied_to_new"] == len(shared)
    assert all("buf" in new_muon.state[p] for p in shared)
    assert all("exp_avg" in new_adamw.state[p] and "buf" not in new_adamw.state[p] for p in routed)


def test_upcycle_rejects_non_divisible_ffn_width():
    old = StubV5Model(StubV5Config(pattern="M", d_ffn=10, kegram_layers=()))
    try:
        T.upcycle(old, None, None, StubMoEConfig(d_hidden=4))
        raise AssertionError("expected ValueError for non-divisible dense FFN width")
    except ValueError as exc:
        msg = str(exc)
        assert "10" in msg and "4" in msg
