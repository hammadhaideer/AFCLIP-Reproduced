"""Parse AF-CLIP logs -> results/metrics.json and tables/summary.csv.

Each run's canonical log is results/logs/<run>/<train>_<shots>_s<seed>.txt, written by the authors' logger.
Sections start with '---...<dataset>...---'; the line 'Average: Sample_CLS_AUROC: x Sample_CLS_AP: x Pixel_AUROC: x ... Pixel_PRO: x'
holds the dataset mean over categories (fractions; multiplied by 100 here). No other rounding is applied.
Mapping: I-AUROC=Sample_CLS_AUROC, I-AP=Sample_CLS_AP, P-AUROC=Pixel_AUROC, P-PRO=Pixel_PRO.
"""
import csv, glob, json, os, re, statistics as st

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
LOGS = os.path.join(ROOT, "results", "logs")
MAP = {"I-AUROC": "Sample_CLS_AUROC", "I-AP": "Sample_CLS_AP", "P-AUROC": "Pixel_AUROC", "P-PRO": "Pixel_PRO"}


def parse(path):
    out, cur = {}, None
    for line in open(path, errors="ignore"):
        m = re.search(r"-{5,}([A-Za-z0-9_]+)-{5,}", line)
        if m:
            cur = m.group(1)
            continue
        if "Average:" in line and cur:
            vals = dict((k, float(v)) for k, v in re.findall(r"(\w+): ([0-9.]+)", line.split("Average:")[1]))
            out[cur] = {k: 100 * vals[v] for k, v in MAP.items() if v in vals}
    return out


def main():
    runs = {}
    for p in sorted(glob.glob(os.path.join(LOGS, "*", "*_s*.txt"))):
        run = os.path.basename(os.path.dirname(p))
        for ds, m in parse(p).items():
            runs[f"{run}|{ds}"] = m
    json.dump(runs, open(os.path.join(ROOT, "results", "metrics.json"), "w"), indent=1)
    paper = json.load(open(os.path.join(ROOT, "paper_values.json")))
    rows = []
    for ds, pv in paper["zeroshot_table1"].items():
        r = next((v for k, v in runs.items() if k.startswith("zeroshot_") and k.endswith("|" + ds)), None)
        if r:
            for m, p in pv.items():
                if m in r:
                    rows.append(dict(setting="0-shot", dataset=ds, metric=m, n_runs=1, mine=round(r[m], 2), std="", paper=p, diff=round(r[m] - p, 2)))
    for ds, shots in paper["fewshot_table2"].items():
        for k, pv in shots.items():
            sel = [v for key, v in runs.items() if key.startswith(f"fewshot{k}_{ds}_seed") and key.endswith("|" + ds)]
            if not sel:
                continue
            for m, (p, ps) in pv.items():
                vals = [v[m] for v in sel]
                mean = sum(vals) / len(vals)
                sd = st.stdev(vals) if len(vals) > 1 else ""
                rows.append(dict(setting=f"{k}-shot", dataset=ds, metric=m, n_runs=len(vals), mine=round(mean, 2),
                                 std="" if sd == "" else round(sd, 2), paper=p, paper_std=ps, diff=round(mean - p, 2)))
    os.makedirs(os.path.join(ROOT, "tables"), exist_ok=True)
    fields = ["setting", "dataset", "metric", "n_runs", "mine", "std", "paper", "paper_std", "diff"]
    with open(os.path.join(ROOT, "tables", "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader(); w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
