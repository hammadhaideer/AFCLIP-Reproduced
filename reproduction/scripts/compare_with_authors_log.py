"""Compare the zero-shot runs with the logs the authors ship next to their weights (weight/train_on_{mvtec,visa}_test_res.txt), line by line.
usage: python reproduction/scripts/compare_with_authors_log.py [official code dir, default: code]"""
import glob, os, re, sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CODE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "..", "code")


def read(path):
    out, ds = {}, None
    for line in open(path, encoding="utf-8", errors="ignore"):
        m = re.search(r"-{5,}([A-Za-z0-9_]+)-{5,}", line)
        if m:
            ds = m.group(1)
        m = re.search(r"(Category (\S+)|Average): (Sample_CLS_AUROC.*)", line)
        if m and ds:
            out[ds, m.group(2) or "Average"] = {k: float(v) for k, v in re.findall(r"([\w-]+): ([\d.]+)", m.group(3))}
    return out


for w, run in (("visa", "zeroshot_visaweights"), ("mvtec", "zeroshot_mvtecweights")):
    ref = read(os.path.join(CODE, "weight", f"train_on_{w}_test_res.txt"))
    mine = read(glob.glob(os.path.join(ROOT, "results", "logs", run, "*.txt"))[0])
    for ds in sorted({d for d, _ in mine}):
        keys = [k for k in mine if k[0] == ds and k in ref]
        diff = [abs(mine[k][m] - ref[k][m]) for k in keys for m in mine[k] if m in ref[k]]
        print(f"{ds}: {len(keys)} rows, {len(diff)} values compared, largest absolute difference {max(diff):.6f}" if diff else f"{ds}: not in the authors' log")
