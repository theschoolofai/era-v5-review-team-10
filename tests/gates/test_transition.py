"""Gate for v5/stage/transition.py with a stand-in for v5.model (tests/support/v5_model_stub.py): name mapping, copying and the optimizer carry.
It tests transition.py's own logic; the real model is not here. CPU. Run: PYTHONPATH=. python -m pytest -q tests/gates/test_transition.py"""
import os, sys
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tests", "support"))
import v5_model_stub as stub
stub.install()
from v5.stage import transition as T
from v5.model.model import V5Model, V5Config
from v5.model.moe import MoEConfig


class BufOpt(torch.optim.Optimizer):
    """A Muon-like optimizer: one momentum buffer per parameter, kept under the key "buf"."""
    def __init__(self, params, lr=0.02): super().__init__(params, dict(lr=lr))
    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is not None:
                    st = self.state[p]; st["buf"] = st.get("buf", torch.zeros_like(p)).mul_(0.9).add_(p.grad); p.add_(st["buf"], alpha=-g["lr"])


def dense(**kw):
    torch.manual_seed(0)
    m = V5Model(V5Config(**kw))
    with torch.no_grad():
        for p in m.parameters(): p.copy_(torch.randn_like(p))
    return m


def stepped(model, opt_cls):
    opt = opt_cls(model.parameters())
    for p in model.parameters(): p.grad = torch.randn_like(p)
    opt.step()
    return opt


def test_grow_copies_follow_the_v4_map_and_originals_are_untouched():
    old = dense(); new, info = T.grow(old, None, None)
    assert len(new.blocks) == 20 and info["copies"] == list(range(8, 20))
    assert new.cfg.pattern == "".join(old.cfg.pattern[j] for j in T.V4_DEPTH_MAP)
    for k, j in enumerate(T.V4_DEPTH_MAP):
        for (n1, p1), (n2, p2) in zip(new.blocks[k].named_parameters(), old.blocks[j].named_parameters()):
            assert n1 == n2 and torch.equal(p1, p2), (k, j, n1)


@pytest.mark.parametrize("mapping", [[0, 1, 2, 3, 4, 5, 6], [0, 1, 2, 3, 4, 5, 6, 8]])
def test_grow_rejects_a_mapping_that_skips_or_invents_a_block(mapping):
    with pytest.raises(ValueError):
        T.grow(dense(), None, None, mapping=mapping)


def test_identity_gate_adds_one_zero_gate_per_copy_only():
    new, info = T.grow(dense(), None, None, identity_gate=True)
    gates = [n for n, _ in new.named_parameters() if n.endswith(".id_gate")]
    assert len(gates) == 12 and all(float(dict(new.named_parameters())[n]) == 0.0 for n in gates)


def test_grow_keeps_each_parameters_own_dtype():
    old = dense().to(torch.bfloat16); old.norm_f.float()           # a bf16 body with an fp32 final norm
    new, _ = T.grow(old, None, None)
    assert new.norm_f.weight.dtype == torch.float32 and new.blocks[0].attn.weight.dtype == torch.bfloat16


def test_upcycle_keeps_each_parameters_own_dtype():
    old = dense().to(torch.bfloat16); old.norm_f.float()
    new, _ = T.upcycle(old, None, None, MoEConfig(num_experts=4, d_hidden=8), epsilon=0.0)
    assert new.norm_f.weight.dtype == torch.float32 and new.blocks[0].mlp_block.sublayer.ffn.W_gate.dtype == torch.bfloat16


@pytest.mark.parametrize("opt_cls", [torch.optim.AdamW, BufOpt])
def test_carry_after_growth_copies_state_to_copies_and_keeps_the_originals(opt_cls):
    old = dense(); oo = stepped(old, opt_cls); new, info = T.grow(old, None, None); no = opt_cls(new.parameters())
    res = T.carry_optimizer(old, [oo], new, [no], info, "copy")
    names = {id(p): n for n, p in new.named_parameters()}; olds = {n: p for n, p in old.named_parameters()}
    got = {names[id(p)]: st for p, st in no.state.items()}
    n_new = len(info["new"])
    assert {k: res[k] for k in ("mode", "carried_unchanged", "copied_to_new", "new_params")} == {"mode": "copy", "carried_unchanged": len(names) - n_new, "copied_to_new": n_new, "new_params": n_new}
    assert res["unowned"] == 0 and res["routed_skipped"] == 0
    for n, st in got.items():
        src = info["copied"][n]
        for k, v in oo.state[olds[src]].items():
            assert torch.equal(st[k], v) if torch.is_tensor(v) else st[k] == v
            if torch.is_tensor(v): assert st[k] is not v                      # a clone, not the old object


def test_carry_reset_gives_the_copies_no_state():
    old = dense(); oo = stepped(old, torch.optim.AdamW); new, info = T.grow(old, None, None); no = torch.optim.AdamW(new.parameters())
    res = T.carry_optimizer(old, [oo], new, [no], info, "reset")
    names = {id(p): n for n, p in new.named_parameters()}; have = {names[id(p)] for p in no.state}
    assert res["copied_to_new"] == 0 and have and not (have & set(info["new"]))


def test_upcycle_carries_shared_state_and_routed_state_from_the_halves():
    old = dense(); oo = stepped(old, BufOpt); moe = MoEConfig(num_experts=4, d_hidden=8)
    new, info = T.upcycle(old, None, None, moe, epsilon=0.1); no = BufOpt(new.parameters())
    T.carry_optimizer(old, [oo], new, [no], info, "copy")
    m, f = new.blocks[0].mlp_block.sublayer.ffn, old.blocks[0].mlp_block.sublayer.ffn
    assert torch.equal(no.state[m.shared_gate.weight]["buf"], oo.state[f.gate_proj.weight]["buf"])
    g = oo.state[f.gate_proj.weight]["buf"]; assert torch.equal(no.state[m.W_gate]["buf"][2], g[:8])          # expert 2 uses half 0
    d = oo.state[f.down_proj.weight]["buf"]; assert torch.allclose(no.state[m.W_down]["buf"][3], d[:, 8:] * 0.1)  # expert 3 uses half 1, x epsilon


def test_upcycle_with_a_non_buf_optimizer_reports_the_routed_experts_it_skipped():
    old = dense(); oo = stepped(old, torch.optim.AdamW); new, info = T.upcycle(old, None, None, MoEConfig(), epsilon=0.1)
    res = T.carry_optimizer(old, [oo], new, [torch.optim.AdamW(new.parameters())], info, "copy")
    assert res["routed_skipped"] == 3 * len(old.blocks)


def test_carry_skips_a_parameter_that_no_optimizer_owns():
    old = dense(); oo = stepped(old, torch.optim.AdamW); new, info = T.grow(old, None, None)
    new.embed.weight.requires_grad_(False)
    no = torch.optim.AdamW([p for p in new.parameters() if p.requires_grad])
    res = T.carry_optimizer(old, [oo], new, [no], info, "copy")                  # must not raise KeyError
    assert res["unowned"] == 1


def test_upcycle_rejects_an_ffn_width_that_does_not_divide_into_experts():
    with pytest.raises(ValueError):
        T.upcycle(dense(d_ff=18), None, None, MoEConfig(num_experts=4, d_hidden=8))


def test_upcycle_routed_momentum_keeps_the_dtype_of_the_dense_state():
    old = dense().to(torch.bfloat16); oo = stepped(old, BufOpt)
    for st in oo.state.values(): st["buf"] = st["buf"].float()            # fp32 momentum under bf16 weights
    new, info = T.upcycle(old, None, None, MoEConfig(), epsilon=0.1); no = BufOpt(new.parameters())
    T.carry_optimizer(old, [oo], new, [no], info, "copy")
    m = new.blocks[0].mlp_block.sublayer.ffn
    assert no.state[m.shared_gate.weight]["buf"].dtype == torch.float32 and no.state[m.W_gate]["buf"].dtype == torch.float32


def shape_routed(model):
    """TSAI's rule: 2-D weights to the Muon-like optimizer, everything else (1-D norms, 3-D stacked experts) to AdamW."""
    ps = [p for p in model.parameters() if p.requires_grad]
    return [BufOpt([p for p in ps if p.dim() == 2]), torch.optim.AdamW([p for p in ps if p.dim() != 2])]


def test_upcycle_does_not_put_a_muon_buffer_into_adamw_state():
    old = dense(); oo = shape_routed(old)
    for p in old.parameters(): p.grad = torch.randn_like(p)
    for o in oo: o.step()
    new, info = T.upcycle(old, None, None, MoEConfig(), epsilon=0.1); no = shape_routed(new)
    res = T.carry_optimizer(old, oo, new, no, info, "copy")
    assert res["skipped_other_optimizer"] == 3 * len(old.blocks)               # W_gate, W_up, W_down of every block: AdamW owns them now
    for p in new.parameters(): p.grad = torch.randn_like(p)
    for o in no: o.step()                                                          # raised KeyError: 'exp_avg' before the fix
    m = new.blocks[0].mlp_block.sublayer.ffn
    assert "exp_avg" in no[1].state[m.W_gate]


def test_carry_keeps_state_whose_owner_class_did_not_change():
    old = dense(); oo = shape_routed(old)
    for p in old.parameters(): p.grad = torch.randn_like(p)
    for o in oo: o.step()
    new, info = T.grow(old, None, None); no = shape_routed(new)
    res = T.carry_optimizer(old, oo, new, no, info, "copy")
    assert res["skipped_other_optimizer"] == 0 and res["unowned"] == 0


def test_the_new_model_is_built_on_the_old_models_device():
    with torch.device("meta"):
        old = V5Model(V5Config())
    new, _ = T.upcycle(old, None, None, MoEConfig(), epsilon=0.1)
    assert all(p.device.type == "meta" for p in new.parameters())               # a CPU new model would be the bug
    grown, _ = T.grow(old, None, None)
    assert all(p.device.type == "meta" for p in grown.parameters())


def test_growth_info_new_lists_parameters_only_not_buffers():
    old = dense(); new, info = T.grow(old, None, None)
    params = {n for n, _ in new.named_parameters()}
    assert info["new"] and set(info["new"]) <= params                              # rope_inv_freq (a buffer) was counted before the fix
    assert not any(n.endswith("rope_inv_freq") for n in info["new"])
    assert "blocks.8.rope_inv_freq" in info["copied"]                                 # but the buffer is still copied with the model
    no = torch.optim.AdamW(new.parameters()); oo = stepped(old, torch.optim.AdamW)
    assert T.carry_optimizer(old, [oo], new, [no], info, "copy")["new_params"] == len(info["new"])


def test_a_new_only_router_keeps_its_own_dtype_while_copied_weights_keep_theirs():
    old = dense().to(torch.bfloat16)
    new, _ = T.upcycle(old, None, None, MoEConfig(), epsilon=0.1)
    m = new.blocks[0].mlp_block.sublayer.ffn
    assert m.router.weight.dtype == torch.float32                                       # built fp32, not demoted to the body's bf16
    assert m.shared_gate.weight.dtype == torch.bfloat16 and m.W_down.dtype == torch.bfloat16 and new.blocks[0].attn.weight.dtype == torch.bfloat16


def test_an_optimizer_with_no_state_yet_carries_nothing_and_does_not_fail():
    old = dense(); oo = torch.optim.AdamW(old.parameters())                      # never stepped: empty state
    new, info = T.grow(old, None, None)
    res = T.carry_optimizer(old, [oo], new, [torch.optim.AdamW(new.parameters())], info, "copy")
    assert res["carried_unchanged"] == 0 and res["copied_to_new"] == 0
    up, uinfo = T.upcycle(old, None, None, MoEConfig(), epsilon=0.1)
    res = T.carry_optimizer(old, [oo], up, [torch.optim.AdamW(up.parameters())], uinfo, "copy")
    assert res["copied_to_new"] == 0 and res["unowned"] == 0


def test_a_one_block_model_grows_by_copying_its_only_block():
    old = dense(pattern="A", kegram_layers=(0,)); new, info = T.grow(old, None, None, mapping=[0, 0])
    assert len(new.blocks) == 2 and info["copies"] == [1]
    for (n1, p1), (n2, p2) in zip(new.blocks[1].named_parameters(), old.blocks[0].named_parameters()):
        assert n1 == n2 and torch.equal(p1, p2) and p1 is not p2
