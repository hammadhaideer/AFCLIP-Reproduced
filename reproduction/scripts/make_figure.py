"""Results figure (shared style, see figstyle.py): paper vs reproduced, from tables/summary.csv."""
import csv, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib.pyplot as plt
import figstyle as F

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
rows = list(csv.DictReader(open(os.path.join(ROOT, "tables", "summary.csv"), encoding="utf-8")))
NAMES = {"mvtec": "MVTec AD", "visa": "VisA", "btad": "BTAD", "dagm": "DAGM", "dtd": "DTD"}
groups = [("0-shot", d) for d in ("mvtec", "visa", "btad", "dagm", "dtd")] + [(f"{k}-shot", d) for d in ("mvtec", "visa") for k in (1, 2, 4)]
os.makedirs(os.path.join(ROOT, "..", "figures"), exist_ok=True)
F.apply()
fig, axes = plt.subplots(2, 1, figsize=(10, 6.6))
for ax, metric, title, floor in zip(axes, ("I-AUROC", "P-PRO"), ("Image-level AUROC (%)", "Pixel-level PRO (%)"), (70, 60)):
    items = []
    for setting, ds in groups:
        r = [x for x in rows if x["setting"] == setting and x["dataset"] == ds and x["metric"] == metric]
        if r:
            r = r[0]
            items.append((f"{NAMES[ds]}\n{setting}", float(r["paper"]), float(r["mine"]), float(r["std"]) if r["std"] else None))
    F.panel(ax, items, title, floor)
F.finish(fig, axes, "AF-CLIP", "Protocol: released weights; zero-shot = one run (default seed), few-shot = mean over 5 runs, seeds 1-5 (bars: std). Paper: ACM MM 2025 Tab. 1 (zero-shot) and Tab. 2 (few-shot).",
         os.path.join(ROOT, "..", "figures", "results.png"))
print("saved")
