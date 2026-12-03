"""Gate for v5/ckpt/run_state.py (RunState passthrough, scalar_gate, SIGTERM flag). CPU. Run: PYTHONPATH=. python -m pytest -q tests/gates/test_run_state.py"""
import json, os, signal, sys
import pytest
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from v5.ckpt import run_state as R


class FakeLoader:
    def __init__(self): self.n = 0; self.skipped = 0
    def state_dict(self): return {"n": self.n}
    def load_state_dict(self, s): self.n = s["n"]
    def next_batch_id(self): return {"position": self.n}
    def next(self): self.n += 1; return self.n
    def add_skip(self, k): self.skipped += k


class FakePeaks:
    def __init__(self): self.v = {"lr": 1.0}; self.cfg = None
    def state_dict(self): return dict(self.v)
    def load_state_dict(self, s, config_peaks=None): self.v = dict(s); self.cfg = config_peaks


def test_run_state_round_trip_goes_through_both_parts():
    a = R.RunState(FakeLoader(), FakePeaks(), config_peaks={"lr": 2.0}); a.next(); a.next(); a.add_skip(3)
    st = a.state_dict(); b = R.RunState(FakeLoader(), FakePeaks(), config_peaks={"lr": 2.0}); b.load_state_dict(st)
    assert b.loader.n == 2 and b.peaks.v == {"lr": 1.0} and b.peaks.cfg == {"lr": 2.0} and a.next_batch_id() == {"position": 2}


def test_scalar_gate_names_the_changed_key():
    before = [{"name": "muon", "lr": 0.02, "betas": [0.9, 0.95]}, {"name": "adamw", "lr": 3e-4}]
    assert R.scalar_gate(before, [dict(g) for g in before]) == []
    after = [dict(before[0], lr=0.01), dict(before[1])]
    p = R.scalar_gate(before, after); assert len(p) == 1 and "key lr" in p[0] and "muon" in p[0]
    assert "group count" in R.scalar_gate(before, before[:1])[0]
    assert any("missing" in x for x in R.scalar_gate([{"name": "g", "a": 1}], [{"name": "g"}]))


def test_sigterm_sets_the_flag_only():
    old = signal.getsignal(signal.SIGTERM)
    try:
        f = R.install_sigterm(); assert f.requested is False
        os.kill(os.getpid(), signal.SIGTERM); assert f.requested is True
    finally:
        signal.signal(signal.SIGTERM, old)


# --- edge cases added in the Team 10 review ------------------------------------------------------------------------

class FakeOpts:
    def __init__(self, opts): self.named = [(str(i), o) for i, o in enumerate(opts)]


def test_group_scalars_reads_a_tensor_lr_as_a_number():
    p = torch.nn.Parameter(torch.zeros(2))
    o = torch.optim.AdamW([p], lr=torch.tensor(1e-3))
    gs = R.group_scalars(FakeOpts([o]))
    assert not any(torch.is_tensor(v) for g in gs for v in g.values())   # the docstring: every NON-tensor value
    assert abs(gs[0]["lr"] - 1e-3) < 1e-9                                 # a float32 tensor read by value
    json.dumps(gs)                                                      # the gate output can be written to a log


def test_scalar_gate_treats_nan_as_equal_to_nan():
    nan = float("nan")
    assert R.scalar_gate([{"name": "g", "lr": nan}], [{"name": "g", "lr": nan}]) == []


def test_scalar_gate_with_no_groups():
    assert R.group_scalars(FakeOpts([])) == [] and R.scalar_gate([], []) == []


def test_exit_retry_is_defined_as_the_docstring_says():
    assert R.EXIT_RETRY == 75


def test_a_failed_peaks_load_leaves_the_loader_where_it_was():
    class BadPeaks(FakePeaks):
        def load_state_dict(self, s, config_peaks=None): raise ValueError("peaks differ from the config")
    a = R.RunState(FakeLoader(), FakePeaks()); a.next(); a.next(); st = a.state_dict()
    b = R.RunState(FakeLoader(), BadPeaks())
    with pytest.raises(ValueError):
        b.load_state_dict(st)
    assert b.loader.n == 0                                              # not half restored


def test_install_sigterm_can_put_the_previous_handler_back():
    old = signal.getsignal(signal.SIGTERM)
    f = R.install_sigterm()
    f.restore()
    assert signal.getsignal(signal.SIGTERM) == old
