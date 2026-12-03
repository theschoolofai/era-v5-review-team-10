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


# --- the README's edge cases: length one, the largest id, a second process ----------------------------------------

def test_length_one_one_group_one_changed_key():
    p = R.scalar_gate([{"lr": 0.1}], [{"lr": 0.2}])
    assert len(p) == 1 and "key lr" in p[0] and "group 0" in p[0]   # no name key: the group is named by its index


def test_the_largest_loader_position_survives_the_json_slot():
    a = R.RunState(FakeLoader(), FakePeaks()); a.loader.n = 2 ** 63 - 1   # the largest int64 position
    st = json.loads(json.dumps(a.state_dict()))                           # the library writes the slot as JSON
    b = R.RunState(FakeLoader(), FakePeaks()); b.load_state_dict(st)
    assert b.loader.n == 2 ** 63 - 1 and b.next_batch_id() == {"position": 2 ** 63 - 1}


_CHILD = r"""
import json, os, sys, time
sys.path.insert(0, sys.argv[1])
from v5.ckpt import run_state as R
flag = R.install_sigterm()
print("ready", flush=True)
t0 = time.time()
while not flag.requested and time.time() - t0 < 20:
    time.sleep(0.01)                     # the training loop polls the flag at step boundaries
sys.exit(R.EXIT_RETRY if flag.requested else 1)
"""


def test_a_second_process_stops_on_sigterm_with_exit_retry():
    import subprocess
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    child = subprocess.Popen([sys.executable, "-c", _CHILD, root], stdout=subprocess.PIPE, text=True)
    assert child.stdout.readline().strip() == "ready"
    child.send_signal(signal.SIGTERM)
    assert child.wait(timeout=30) == R.EXIT_RETRY == 75


def test_run_state_saved_in_one_process_loads_in_another(tmp_path):
    import subprocess
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    here = os.path.dirname(os.path.abspath(__file__))
    out = tmp_path / "slot.json"
    code = ("import json, sys; sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[2]);"
            "from v5.ckpt import run_state as R; from test_run_state import FakeLoader, FakePeaks;"
            "a = R.RunState(FakeLoader(), FakePeaks()); a.next(); a.next(); a.next();"
            "open(sys.argv[3], 'w').write(json.dumps(a.state_dict()))")
    subprocess.run([sys.executable, "-c", code, root, here, str(out)], check=True, timeout=60)
    b = R.RunState(FakeLoader(), FakePeaks()); b.load_state_dict(json.loads(out.read_text()))
    assert b.loader.n == 3 and b.peaks.v == {"lr": 1.0}
