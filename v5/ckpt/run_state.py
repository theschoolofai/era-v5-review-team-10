"""Glue between the V5 training state and the Team 7 checkpoint library (v5/ckpt/ckpt.py, copied from the lab repo teams/07-infrastructure/ckpt, unchanged except three import paths).  [v5prod/v5/ckpt/run_state.py]

WHAT THE LIBRARY SAVES: model + optimizer tensors through DCP, RNG, and the loader state. It has one slot for the loader. V5 needs two more things to round-trip that DCP does not carry: the peak
learning rates (LRPeaks, the resume bug of arch doc section 6) and the step counter. RunState is the object put in the loader slot: its state_dict holds {"loader": ..., "lr_peaks": ...}, so both
travel in extra_rank<r>.json and in the manifest comparison, outside DCP's optimizer machinery. The two optimizers (Muon, AdamW) are passed to DCP as a LIST (get_state_dict accepts it).
SECOND FINDING OF section 6: the library restore checks verify tensors and a digest of scalars it can see in the DCP state dict, but a hyperparameter held anywhere else (a custom group key, a Muon option) is
blind to it. `scalar_gate` below compares EVERY value of every param group except `params` (lr, betas, eps, weight decay, momentum, nesterov, ns options, name) before and after a restore; tensor values are compared as plain numbers.
SIGTERM: `install_sigterm` sets a flag the training loop polls; the loop saves at the next step boundary and exits with EXIT_RETRY (75) so Slurm/the queue requeues it.
"""
from __future__ import annotations

import copy
import math
import signal
from typing import Optional

import torch


class RunState:
    """Loader + LRPeaks behind the loader interface of the Team 7 contract."""

    def __init__(self, loader, peaks, config_peaks: Optional[dict] = None):
        self.loader, self.peaks, self.config_peaks = loader, peaks, config_peaks

    def state_dict(self) -> dict:
        return {"loader": self.loader.state_dict(), "lr_peaks": self.peaks.state_dict()}

    def load_state_dict(self, st: dict) -> None:
        missing = [k for k in ("loader", "lr_peaks") if k not in st]
        if missing:
            raise KeyError(f"RunState state is missing {missing}")   # checked first: nothing is loaded from a partial state
        before = copy.deepcopy(self.loader.state_dict())   # a copy: a loader may hand out its live dict and load in place
        self.loader.load_state_dict(st["loader"])            # raises ValueError on another manifest (the library turns it into DataManifestError)
        try:
            self.peaks.load_state_dict(st["lr_peaks"], config_peaks=self.config_peaks)
        except Exception:
            self.loader.load_state_dict(before)              # the peaks refused: put the loader back, so a failed restore changes nothing
            raise

    def next_batch_id(self):
        return self.loader.next_batch_id()

    def next(self):
        return self.loader.next()

    def add_skip(self, k):
        self.loader.add_skip(k)


def optimizer_list(opt) -> list:
    """The Optimizers wrapper -> the list DCP wants."""
    return [o for _, o in opt.named]


def _snap(v):
    """A copy of one group value: tuples and lists become lists at any depth, dicts are copied, a 0-d tensor becomes {"tensor": number, "dtype": ...}, other tensors become lists."""
    if v is None or type(v) in (float, int, str, bool):
        return v
    if isinstance(v, torch.Tensor):
        v = v.detach().cpu()
        if v.dim() == 0:
            return {"tensor": v.item(), "dtype": str(v.dtype)}    # a 0-d tensor lr keeps its dtype: fp32 -> bf16 changes the rate a step uses
        return v.tolist()
    if isinstance(v, (tuple, list)):
        return [_snap(x) for x in v]
    if isinstance(v, dict):
        return {k: _snap(x) for k, x in v.items()}
    return v


def _same(a, b) -> bool:
    """Equality for snapshot values: NaN equals NaN, and a list equals a tuple with the same items (a restore may change one into the other)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b          # True is not 1: a bool turning into an int is a change (Python says True == 1)
    if type(a) in (int, str) or a is None:
        return a == b
    if isinstance(a, float):
        return a == b or (isinstance(b, float) and math.isnan(a) and math.isnan(b))
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    return a == b


_MISSING = object()   # a key absent on one side; never equal to any real value, including the string "<missing>"


def group_scalars(opt) -> list:
    """Every value of every param group except `params`, in order, as a copy (the scalar-restore gate compares these)."""
    out = []
    for o in optimizer_list(opt):
        for pg in o.param_groups:
            out.append({k: _snap(v) for k, v in pg.items() if k != "params"})
    return out


def scalar_gate(before: list, after: list, ignore=()) -> list:
    """Problems found comparing group_scalars() before a save and after a restore; empty = identical.
    `ignore` names group keys that are not optimizer hyperparameters and are restored elsewhere: a torch LR scheduler adds `initial_lr` to every group,
    and a restore through DCP into a fresh optimizer does not bring it back, so a run that uses torch schedulers passes ignore=("initial_lr",)."""
    problems = []
    if len(before) != len(after):
        return [f"group count {len(before)} vs {len(after)}"]
    for i, (a, b) in enumerate(zip(before, after)):
        for k in sorted((set(a) | set(b)) - set(ignore)):
            if not _same(a.get(k, _MISSING), b.get(k, _MISSING)):
                problems.append(f"group {a.get('name', i)} key {k}: saved {a[k] if k in a else '<missing>'} restored {b[k] if k in b else '<missing>'}")
    return problems


EXIT_RETRY = 75   # the exit code the module docstring promises: Slurm / the queue requeues a job that leaves with it (EX_TEMPFAIL)


class SigtermFlag:
    def __init__(self):
        self.requested = False
        self.previous = None     # the handler install_sigterm replaced, so it can be put back

    def restore(self) -> None:
        """Put back the handler that was there before install_sigterm (a test, or a second trainer in the same process)."""
        if self.previous is not None:
            signal.signal(signal.SIGTERM, self.previous); self.previous = None

    def _handler(self, signum, frame):
        self.requested = True


def install_sigterm(flag: Optional[SigtermFlag] = None) -> SigtermFlag:
    flag = flag or SigtermFlag()
    prev = signal.signal(signal.SIGTERM, flag._handler)
    if prev != flag._handler:        # a second install with the same flag must not make the flag its own "previous" handler
        flag.previous = prev
    return flag
