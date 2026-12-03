"""Gate for v5/ckpt/run_state.py (RunState passthrough, scalar_gate, SIGTERM flag). CPU. Run: PYTHONPATH=. python -m pytest -q tests/gates/test_run_state.py"""
import json
import math
import os
import signal
import subprocess
import sys
import time

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from v5.ckpt import run_state as R


class FakeLoader:
    def __init__(self): self.n = 0; self.skipped = 0
    def state_dict(self): return {"n": self.n, "skipped": self.skipped}
    def load_state_dict(self, s): self.n = s["n"]; self.skipped = s.get("skipped", 0)
    def next_batch_id(self): return {"position": self.n}
    def next(self): self.n += 1; return self.n
    def add_skip(self, k): self.skipped += k


class FakePeaks:
    def __init__(self, fail_on_load: bool = False):
        self.v = {"lr": 1.0}
        self.cfg = None
        self.fail_on_load = fail_on_load

    def state_dict(self): return dict(self.v)

    def load_state_dict(self, s, config_peaks=None):
        if self.fail_on_load:
            raise ValueError("peak mismatch")
        self.v = dict(s)
        self.cfg = config_peaks


class FakeOptimizers:
    def __init__(self, named):
        self.named = list(named)


class FakeOpt:
    def __init__(self, param_groups):
        self.param_groups = param_groups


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


def test_empty_length_one_and_largest_id_edges():
    # Empty optimizer list and empty scalar_gate
    empty_opt = FakeOptimizers([])
    assert R.optimizer_list(empty_opt) == []
    assert R.group_scalars(empty_opt) == []
    assert R.scalar_gate([], []) == []

    # Length-one optimizer group
    one_opt = FakeOptimizers([("adamw", FakeOpt([{"name": "single", "lr": 1e-4, "betas": (0.9, 0.99), "params": []}]))])
    gs = R.group_scalars(one_opt)
    assert len(gs) == 1 and gs[0]["betas"] == [0.9, 0.99]
    assert R.scalar_gate(gs, json.loads(json.dumps(gs))) == []

    # Largest 64-bit signed integer ID round-trips cleanly through JSON
    max_id = (1 << 63) - 1
    rs = R.RunState(FakeLoader(), FakePeaks())
    rs.loader.n = max_id
    rs.add_skip(max_id)
    roundtripped = json.loads(json.dumps(rs.state_dict()))
    rs2 = R.RunState(FakeLoader(), FakePeaks())
    rs2.load_state_dict(roundtripped)
    assert rs2.next_batch_id() == {"position": max_id}
    assert rs2.loader.skipped == max_id


def test_run_state_load_is_atomic_on_error_or_missing_keys():
    rs = R.RunState(FakeLoader(), FakePeaks(fail_on_load=True))
    rs.loader.n = 7
    with pytest.raises(KeyError):
        rs.load_state_dict({"loader": {"n": 99}})
    assert rs.loader.n == 7  # untouched on missing key

    with pytest.raises(ValueError, match="peak mismatch"):
        rs.load_state_dict({"loader": {"n": 99}, "lr_peaks": {"lr": 0.5}})
    assert rs.loader.n == 7  # rolled back atomically


def test_scalar_gate_strict_types_tensors_nan_sentinel_and_aliasing():
    # bool vs int must NOT silently pass
    assert len(R.scalar_gate([{"name": "g", "nesterov": True}], [{"name": "g", "nesterov": 1}])) == 1
    assert len(R.scalar_gate([{"name": "g", "amsgrad": False}], [{"name": "g", "amsgrad": 0}])) == 1

    # Literal "<missing>" value must not collide with absent key
    assert len(R.scalar_gate([{"name": "g", "tag": "<missing>"}], [{"name": "g"}])) == 1

    # NaN == NaN unchanged, NaN vs finite caught
    assert R.scalar_gate([{"name": "g", "x": float("nan")}], [{"name": "g", "x": float("nan")}]) == []
    assert len(R.scalar_gate([{"name": "g", "x": float("nan")}], [{"name": "g", "x": 0.0}])) == 1

    # Snapshot resists later in-place mutation of mutable group values & nested tuples
    pg = {"name": "g", "nested": (1, (2, 3)), "tags": ["a"], "params": []}
    opt = FakeOptimizers([("m", FakeOpt([pg]))])
    before = R.group_scalars(opt)
    pg["tags"].append("mutated")
    after = R.group_scalars(opt)
    assert len(R.scalar_gate(before, after)) == 1
    assert before[0]["nested"] == [1, [2, 3]]

    # 0-d scalar tensor hyperparameter (PyTorch 2.x capturable lr) is JSON-safe & dtype-checked; multi-element tensors skipped
    opt_fp32 = FakeOptimizers([("a", FakeOpt([{"name": "g", "lr": torch.tensor(3e-4, dtype=torch.float32), "vec": torch.zeros(4), "params": []}]))])
    opt_bf16 = FakeOptimizers([("a", FakeOpt([{"name": "g", "lr": torch.tensor(3e-4, dtype=torch.bfloat16), "vec": torch.ones(4), "params": []}]))])
    s_fp32 = R.group_scalars(opt_fp32)
    s_bf16 = R.group_scalars(opt_bf16)
    assert "vec" not in s_fp32[0]
    assert json.loads(json.dumps(s_fp32)) == s_fp32
    probs = R.scalar_gate(s_fp32, s_bf16)
    assert len(probs) == 1 and "key lr" in probs[0]

    nested = [torch.zeros(4), {"vec": torch.zeros(4), "lr": torch.tensor(0.5)}]
    opt = FakeOptimizers([("a", FakeOpt([{"nested": nested, "vector_lr": torch.tensor([0.5])}]))])
    snapshot = R.group_scalars(opt)
    assert snapshot == [{"nested": [{"lr": {"__tensor_scalar__": 0.5, "dtype": "torch.float32"}}]}]
    assert json.loads(json.dumps(snapshot)) == snapshot

    # Optional ignore for scheduler bookkeeping keys (e.g. initial_lr on DCP restore)
    saved = [{"name": "adamw", "lr": 3e-4, "initial_lr": 3e-4}]
    restored = [{"name": "adamw", "lr": 3e-4}]
    assert len(R.scalar_gate(saved, restored)) == 1
    assert R.scalar_gate(saved, restored, ignore=("initial_lr",)) == []
    assert len(R.scalar_gate(saved, [{"name": "adamw", "lr": 1e-4}], ignore=("initial_lr",))) == 1


def test_sigterm_uninstall_and_second_process_delivery(tmp_path):
    # Uninstall restores original handler cleanly
    old = signal.getsignal(signal.SIGTERM)
    f = R.install_sigterm()
    f.uninstall()
    assert signal.getsignal(signal.SIGTERM) == old

    # Second process receives SIGTERM from parent and exits with EXIT_RETRY (75)
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ready = tmp_path / "ready.txt"
    state_file = tmp_path / "state.json"
    child_code = f"""
import json, pathlib, sys, time
sys.path.insert(0, {repo_root!r})
from v5.ckpt import run_state as R
flag = R.install_sigterm()
pathlib.Path({str(ready)!r}).write_text("ready")
deadline = time.monotonic() + 10.0
while not flag.requested and time.monotonic() < deadline:
    time.sleep(0.01)
if flag.requested:
    pathlib.Path({str(state_file)!r}).write_text(json.dumps({{"requested": True, "exit_code": R.EXIT_RETRY}}))
    sys.exit(R.EXIT_RETRY)
sys.exit(2)
"""
    proc = subprocess.Popen([sys.executable, "-c", child_code])
    deadline = time.monotonic() + 10.0
    while not ready.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert ready.exists()
    proc.send_signal(signal.SIGTERM)
    rc = proc.wait(timeout=10)
    assert rc == R.EXIT_RETRY == 75
    assert json.loads(state_file.read_text()) == {"requested": True, "exit_code": 75}
