"""Gate for v5/stage/transition.py: optimizer carry over a depth growth and an MoE upcycle, and the dtype of copied tensors.
CPU. v5.model is not in this repository, so tests/gates/_v5_model_stub.py stands in for it (only the attributes
transition.py touches). Run: PYTHONPATH=. python -m pytest -q tests/gates/test_transition.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pytest
import torch
import _v5_model_stub as S
S.install()
from v5.stage import transition as T  # noqa: E402


class ToyMuon(torch.optim.Optimizer):
    """Keeps a momentum buffer under state["buf"] in fp32, as a Muon with fp32 momentum does."""
    def __init__(self, params, lr=0.02):
        super().__init__(params, dict(lr=lr))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(p, dtype=torch.float32)
                st["buf"].mul_(0.9).add_(p.grad.float())
                p.add_(st["buf"].to(p.dtype), alpha=-g["lr"])


def _train_one_step(model, opts):
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    for o in opts:
        o.step()


def _dense(blocks=2, dtype=torch.float32):
    torch.manual_seed(0)
    return S.V5Model(S.V5Config(pattern="A" * blocks, kegram_layers=(0,))).to(dtype)


def _split_opts(model, frozen=()):
    two_d = [p for n, p in model.named_parameters() if p.dim() == 2 and n not in frozen]
    other = [p for n, p in model.named_parameters() if p.dim() != 2 and n not in frozen]
    return [ToyMuon(two_d), torch.optim.AdamW(other, lr=1e-3)]


def test_grow_copy_mode_clones_state_and_reset_gives_none():
    old = _dense(2); oo = _split_opts(old); _train_one_step(old, oo)
    new, info = T.grow(old, None, None, mapping=[0, 1, 0])
    assert info["copies"] == [2]
    for mode, expect_state in (("copy", True), ("reset", False)):
        no = _split_opts(new)
        r = T.carry_optimizer(old, oo, new, no, info, mode=mode)
        p_copy = dict(new.named_parameters())["blocks.2.attn.weight"]
        p_orig = dict(new.named_parameters())["blocks.0.attn.weight"]
        assert ("buf" in no[0].state[p_copy]) is expect_state
        assert "buf" in no[0].state[p_orig]                       # the original always keeps its state
        if expect_state:                                             # a clone, not the same tensor
            assert no[0].state[p_copy]["buf"].data_ptr() != no[0].state[p_orig]["buf"].data_ptr()
        assert r["mode"] == mode


def test_a_new_parameter_outside_every_optimizer_is_skipped_not_a_crash():
    old = _dense(2); oo = _split_opts(old); _train_one_step(old, oo)
    new, info = T.grow(old, None, None, mapping=[0, 1, 0])
    no = _split_opts(new, frozen=("blocks.2.attn.weight",))       # a frozen copy: no optimizer owns it
    r = T.carry_optimizer(old, oo, new, no, info, mode="copy")
    assert r["skipped_no_optimizer"] >= 1


def test_copied_tensors_never_change_dtype_silently():
    old = _dense(2, torch.bfloat16)
    for b in old.blocks:                                              # a mixed-precision model: norms stay fp32
        b.norm.float()
        with torch.no_grad():
            b.norm.weight.add_(1e-3)                                    # a value bf16 cannot hold
    with pytest.raises(RuntimeError, match="dtype"):
        T.grow(old, None, None, mapping=[0, 1, 0])


def _dense_for_upcycle():
    torch.manual_seed(0)
    return S.V5Model(S.V5Config(pattern="AA", d_ff=16)).to(torch.bfloat16)


def _upcycle(old):
    return T.upcycle(old, None, None, S.MoEConfig(num_experts=4, d_hidden=8), epsilon=0.1)


def test_upcycle_keeps_the_momentum_dtype_of_the_source():
    old = _dense_for_upcycle(); oo = _split_opts(old); _train_one_step(old, oo)
    new, info = _upcycle(old)
    w_gate = [p for n, p in new.named_parameters() if n.endswith("W_gate")]
    no = [ToyMuon([p for p in new.parameters() if p.dim() in (2, 3)]),
          torch.optim.AdamW([p for p in new.parameters() if p.dim() not in (2, 3)], lr=1e-3)]
    T.carry_optimizer(old, oo, new, no, info, mode="copy")
    buf = no[0].state[w_gate[0]]["buf"]
    assert buf.dtype == torch.float32                                 # the dense momentum was fp32; a bf16 cast loses it


def test_upcycle_does_not_put_a_muon_buffer_into_adamw_state():
    old = _dense_for_upcycle(); oo = _split_opts(old); _train_one_step(old, oo)
    new, info = _upcycle(old)
    no = _split_opts(new)                                             # shape routing: the 3-D expert stacks go to AdamW
    r = T.carry_optimizer(old, oo, new, no, info, mode="copy")
    _train_one_step(new, no)                                          # AdamW raises KeyError('step') on a {"buf"} state
    assert r["skipped_other_optimizer"] >= 3


def test_upcycle_routed_down_momentum_is_scaled_by_epsilon():
    old = _dense_for_upcycle(); oo = _split_opts(old); _train_one_step(old, oo)
    new, info = _upcycle(old)
    no = [ToyMuon([p for p in new.parameters() if p.dim() in (2, 3)]),
          torch.optim.AdamW([p for p in new.parameters() if p.dim() not in (2, 3)], lr=1e-3)]
    T.carry_optimizer(old, oo, new, no, info, mode="copy")
    d_old = oo[0].state[old.blocks[0].mlp_block.sublayer.ffn.down_proj.weight]["buf"]
    w_down = new.blocks[0].mlp_block.sublayer.ffn.W_down
    assert torch.allclose(no[0].state[w_down]["buf"][0].float(), d_old[:, :8] * 0.1, rtol=1e-2, atol=1e-3)  # dtype aside


# --- the README's edge cases: empty input, length one, the largest id ---------------------------------------------

def test_empty_optimizer_state_carries_nothing_and_does_not_fail():
    old = _dense(2); oo = _split_opts(old)                            # no step taken: every optimizer state is empty
    new, info = T.grow(old, None, None, mapping=[0, 1, 0])
    no = _split_opts(new)
    r = T.carry_optimizer(old, oo, new, no, info, mode="copy")
    assert (r["carried_unchanged"], r["copied_to_new"]) == (0, 0) and all(not o.state for o in no)


def test_length_one_model_grows_by_copying_its_only_block():
    old = _dense(1); oo = _split_opts(old); _train_one_step(old, oo)
    new, info = T.grow(old, None, None, mapping=[0, 0])
    assert len(new.blocks) == 2 and info["copies"] == [1]
    assert torch.equal(new.blocks[1].attn.weight, old.blocks[0].attn.weight)
    no = _split_opts(new); T.carry_optimizer(old, oo, new, no, info, mode="copy")
    assert torch.equal(no[0].state[new.blocks[1].attn.weight]["buf"], oo[0].state[old.blocks[0].attn.weight]["buf"])


def test_largest_block_id_of_the_v4_map_is_a_copy_of_the_last_old_block():
    old = _dense(8); oo = _split_opts(old); _train_one_step(old, oo)
    new, info = T.grow(old, None, None)                               # V4_DEPTH_MAP: 8 -> 20 blocks
    assert len(new.blocks) == 20 and 19 in info["copies"] and T.V4_DEPTH_MAP[19] == 7
    assert torch.equal(new.blocks[19].attn.weight, old.blocks[7].attn.weight)   # block 19: two-digit name, parsed right
    assert torch.equal(new.blocks[7].attn.weight, old.blocks[7].attn.weight)    # the original stays where it was
    no = _split_opts(new); T.carry_optimizer(old, oo, new, no, info, mode="copy")
    s19 = no[0].state[new.blocks[19].attn.weight]["buf"]
    assert torch.equal(s19, oo[0].state[old.blocks[7].attn.weight]["buf"])
    assert s19.data_ptr() != no[0].state[new.blocks[7].attn.weight]["buf"].data_ptr()


def test_a_mapping_with_an_id_past_the_last_block_is_refused():
    old = _dense(2)
    with pytest.raises(ValueError, match="every old block"):
        T.grow(old, None, None, mapping=[0, 1, 2])
