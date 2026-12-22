"""Check that fast_compute_pro equals the authors' compute_pro on random blob masks (needs the authors' code dir).
   python reproduction/tests/test_fast_pro.py <authors code dir>"""
import os, sys, numpy as np, pandas as pd
code = os.path.abspath(sys.argv[1]); sys.path.insert(0, code); os.chdir(code)
if not hasattr(pd.DataFrame, "append"):
    def _append(self, other, ignore_index=False, **kw):
        other = pd.DataFrame([other]) if isinstance(other, dict) else other
        return pd.concat([self, other], ignore_index=ignore_index).infer_objects()
    pd.DataFrame.append = _append
import util.utils as U
orig = U.compute_pro
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "run_afclip.py"), encoding="utf-8").read()
start = src.index("def fast_compute_pro"); end = src.index("_u.compute_pro")
import numpy as np
from skimage import measure
from sklearn.metrics import auc
exec(src[start:end])
rng = np.random.default_rng(0)
for trial in range(3):
    n, h = 12, 96
    masks = np.zeros((n, h, h), dtype=int)
    for i in range(n):
        for _ in range(rng.integers(0, 3)):
            y, x, r = rng.integers(10, h - 10, 2).tolist() + [int(rng.integers(3, 9))]
            yy, xx = np.ogrid[:h, :h]; masks[i][(yy - y) ** 2 + (xx - x) ** 2 <= r * r] = 1
    amaps = rng.random((n, h, h)) + masks * 0.35
    a, b = orig(masks, amaps.copy()), fast_compute_pro(masks, amaps.copy())
    print(trial, a, b, abs(a - b)); assert abs(a - b) < 1e-9
print("fast_compute_pro == compute_pro")
