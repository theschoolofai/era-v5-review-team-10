"""Glue between the V5 training state and the Team 7 checkpoint library (v5/ckpt/ckpt.py, copied from the lab repo teams/07-infrastructure/ckpt, unchanged except three import paths).  [v5prod/v5/ckpt/run_state.py]

WHAT THE LIBRARY SAVES: model + optimizer tensors through DCP, RNG, and the loader state. It has one slot for the loader. V5 needs LRPeaks (the resume bug of arch doc section 6) to round-trip outside DCP's optimizer machinery (step lives in the Team 7 checkpoint metadata / loader). RunState is the object put in the loader slot: its state_dict holds {"loader": ..., "lr_peaks": ...}, so both travel in extra_rank<r>.json and in the manifest comparison, outside DCP's optimizer machinery. The two optimizers (Muon, AdamW) are passed to DCP as a LIST (get_state_dict accepts it).
SECOND FINDING OF section 6: the library restore checks verify tensors and a digest of scalars it can see in the DCP state dict, but a hyperparameter held anywhere else (a custom group key, a Muon option) is blind to it. `scalar_gate` below compares EVERY non-tensor value (and 0-d scalar tensor hyperparameter, such as capturable lr) of every param group (lr, betas, eps, weight decay, momentum, nesterov, ns options, name) before and after a restore.
SIGTERM: `install_sigterm` sets a flag the training loop polls; the loop saves at the next step boundary and exits with EXIT_RETRY (75) so Slurm/the queue requeues it.
"""
from __future__ import annotations

import copy
import math
import signal
from typing import Any, Optional

import torch

EXIT_RETRY = 75
_MISSING = object()


class RunState:
    """Loader + LRPeaks behind the loader interface of the Team 7 contract."""

    def __init__(self, loader, peaks, config_peaks: Optional[dict] = None):
        self.loader, self.peaks, self.config_peaks = loader, peaks, config_peaks

    def state_dict(self) -> dict:
        return {"loader": self.loader.state_dict(), "lr_peaks": self.peaks.state_dict()}

    def load_state_dict(self, st: dict) -> None:
        if not isinstance(st, dict) or "loader" not in st or "lr_peaks" not in st:
            missing = [k for k in ("loader", "lr_peaks") if not isinstance(st, dict) or k not in st]
            raise KeyError(f"RunState state_dict missing required key(s): {missing}")
        prev_loader = copy.deepcopy(self.loader.state_dict())
        self.loader.load_state_dict(st["loader"])  # raises ValueError on another manifest (the library turns it into DataManifestError)
        try:
            self.peaks.load_state_dict(st["lr_peaks"], config_peaks=self.config_peaks)
        except Exception:
            self.loader.load_state_dict(prev_loader)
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


def _normalize_scalar(v: Any) -> Any:
    if torch.is_tensor(v):
        if v.ndim == 0:
            return {"__tensor_scalar__": v.detach().cpu().item(), "dtype": str(v.dtype)}
        return _MISSING
    if isinstance(v, (list, tuple)):
        return [x for x in map(_normalize_scalar, v) if x is not _MISSING]
    if isinstance(v, dict):
        normalized = {k: _normalize_scalar(val) for k, val in v.items()}
        return {k: val for k, val in normalized.items() if val is not _MISSING}
    return copy.deepcopy(v)


def _scalars_equal(a: Any, b: Any) -> bool:
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if isinstance(a, float) and isinstance(b, float):
        if math.isnan(a) and math.isnan(b):
            return True
        return a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_scalars_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_scalars_equal(a[k], b[k]) for k in a)
    return type(a) is type(b) and a == b


def group_scalars(opt) -> list:
    """Every non-tensor value (plus 0-d scalar tensor hyperparameters) of every param group, in order, as fresh JSON-safe snapshots."""
    out = []
    for o in optimizer_list(opt):
        for pg in o.param_groups:
            snap = {}
            for k, v in pg.items():
                if k == "params":
                    continue
                norm = _normalize_scalar(v)
                if norm is not _MISSING:
                    snap[k] = norm
            out.append(snap)
    return out


def scalar_gate(before: list, after: list, ignore=()) -> list:
    """Problems found comparing group_scalars() before a save and after a restore; empty = identical.
    `ignore` optionally skips scheduler bookkeeping keys (e.g. `("initial_lr",)` after DCP restore)."""
    problems = []
    if len(before) != len(after):
        return [f"group count {len(before)} vs {len(after)}"]
    ignored = set(ignore)
    for i, (a, b) in enumerate(zip(before, after)):
        for k in sorted((set(a) | set(b)) - ignored):
            va = a.get(k, _MISSING)
            vb = b.get(k, _MISSING)
            if va is _MISSING or vb is _MISSING or not _scalars_equal(va, vb):
                sa = "<missing>" if va is _MISSING else va
                sb = "<missing>" if vb is _MISSING else vb
                problems.append(f"group {a.get('name', i)} key {k}: saved {sa} restored {sb}")
    return problems


class SigtermFlag:
    def __init__(self):
        self.requested = False
        self._prev_handler = None
        self._installed = False

    def _handler(self, signum, frame):
        self.requested = True

    def uninstall(self) -> None:
        if self._installed:
            signal.signal(signal.SIGTERM, self._prev_handler)
            self._installed = False


def install_sigterm(flag: Optional[SigtermFlag] = None) -> SigtermFlag:
    flag = flag or SigtermFlag()
    flag._prev_handler = signal.signal(signal.SIGTERM, flag._handler)
    flag._installed = True
    return flag
