"""Thin launcher around the authors' unmodified main.py.

Two compatibility shims, both outside the authors' files and neither touching the method or the metrics:
  1. pandas >= 2 removed DataFrame.append, which the authors' compute_pro() (util/utils.py) calls once per
     threshold. A concat-based drop-in with identical semantics is installed.
  2. compute_pro() re-labels every ground-truth mask at every one of its 200 thresholds, which makes the PRO
     metric take hours on a shared CPU. `fast_compute_pro` (below) computes exactly the same quantity: the regions are
     extracted once per mask, and "fraction of a region above threshold t" is read from sorted scores. The test
     reproduction/tests/test_fast_pro.py checks agreement with the authors' function to 1e-9.
  3. main.py instantiates ALL eleven dataset classes before it looks at --test_dataset, and each constructor
     lists its directory on disk. For dataset folders that are absent (here: the six medical datasets) the class
     is replaced by an inert placeholder; a requested dataset is never replaced.

usage: python reproduction/run_afclip.py --code <authors code dir> -- <arguments passed to main.py>
"""
import argparse, os, runpy, sys

ap = argparse.ArgumentParser()
ap.add_argument("--code", required=True)
ap.add_argument("rest", nargs=argparse.REMAINDER)
a = ap.parse_args()
rest = [x for x in a.rest if x != "--"]
code = os.path.abspath(a.code)
os.chdir(code)
sys.path.insert(0, code)

import pandas as pd
if not hasattr(pd.DataFrame, "append"):
    def _append(self, other, ignore_index=False, **kw):
        if isinstance(other, dict):
            other = pd.DataFrame([other])
        return pd.concat([self, other], ignore_index=ignore_index).infer_objects()
    pd.DataFrame.append = _append

import numpy as np
from skimage import measure
from sklearn.metrics import auc
import util.utils as _u


def fast_compute_pro(masks, amaps, num_th=200):
    """Same definition as the authors' compute_pro (util/utils.py): per-region overlap averaged over all regions,
    FPR over all normal pixels, thresholds np.arange(min, max, (max-min)/num_th), FPR<0.3 normalised, AUC of PRO vs FPR."""
    assert amaps.shape == masks.shape and amaps.ndim == 3 and set(masks.flatten()) == {0, 1}
    min_th, max_th = amaps.min(), amaps.max()
    delta = (max_th - min_th) / num_th
    ths = np.arange(min_th, max_th, delta)
    region_scores = []
    for amap, mask in zip(amaps, masks):
        for region in measure.regionprops(measure.label(mask)):
            region_scores.append(np.sort(amap[region.coords[:, 0], region.coords[:, 1]]))
    normal = np.sort(amaps[masks == 0].reshape(-1))
    pro = np.zeros(len(ths))
    for sc in region_scores:  # fraction of the region strictly above th
        pro += 1.0 - np.searchsorted(sc, ths, side="right") / sc.size
    pro /= len(region_scores)
    fpr = 1.0 - np.searchsorted(normal, ths, side="right") / normal.size
    keep = fpr < 0.3
    pro, fpr = pro[keep], fpr[keep]
    fpr = fpr / fpr.max()
    return auc(fpr, pro)


_u.compute_pro = fast_compute_pro

data_dir = rest[rest.index("--data_dir") + 1]
folders = {"ISICDataset": "ISIC2016", "ClinicDBDataset": "CVC-ClinicDB", "ColonDBDataset": "CVC-ColonDB",
           "Br35HDataset": "Br35H", "BrainMRIDataset": "BrainMRI", "KvasirDataset": "Kvasir"}
import dataset
class _AbsentDataset:  # placeholder for a dataset whose folder does not exist; never evaluated
    def __init__(self, *args, **kwargs):
        pass
for cls, folder in folders.items():
    if not os.path.isdir(os.path.join(data_dir, folder)):
        setattr(dataset, cls, _AbsentDataset)

sys.argv = ["main.py"] + rest
runpy.run_path(os.path.join(code, "main.py"), run_name="__main__")
