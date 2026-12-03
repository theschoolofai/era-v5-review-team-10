"""CPU profile of grow (V4 map, 8 -> 20 blocks) and carry_optimizer on the stand-in model of tests/gates/_v5_model_stub.py.
Run: PYTHONPATH=. python tests/perf/profile_transition.py. The stand-in is a skeleton (norm, attention projection, SwiGLU FFN), not the V5 model."""
import cProfile, pstats, io, sys, time, os
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tests", "gates"))
import torch, _v5_model_stub as S
S.install()
from v5.stage import transition as T
from test_transition import ToyMuon, _train_one_step
torch.manual_seed(0); torch.set_num_threads(4)
cfg = S.V5Config(d_model=1024, d_ff=4096, pattern="A" * 8)
old = S.V5Model(cfg)
oo = [ToyMuon([p for p in old.parameters() if p.dim() == 2]), torch.optim.AdamW([p for p in old.parameters() if p.dim() != 2])]
_train_one_step(old, oo)
nparam = sum(p.numel() for p in old.parameters())
t0 = time.perf_counter(); pr = cProfile.Profile(); pr.enable()
new, info = T.grow(old, None, None)
t1 = time.perf_counter()
no = [ToyMuon([p for p in new.parameters() if p.dim() == 2]), torch.optim.AdamW([p for p in new.parameters() if p.dim() != 2])]
t2 = time.perf_counter()
r = T.carry_optimizer(old, oo, new, no, info, mode="copy")
t3 = time.perf_counter(); pr.disable()
print(f"old params {nparam/1e6:.1f}M, new {sum(p.numel() for p in new.parameters())/1e6:.1f}M; grow {t1-t0:.2f}s (model build + copy), carry {t3-t2:.2f}s; {r}")
s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(6); print("\n".join(s.getvalue().splitlines()[:22]))
