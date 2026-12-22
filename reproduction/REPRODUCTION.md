# AF-CLIP (ACM MM 2025) - reproduction report

Independent reproduction. Paper: Fang, Lv, Su, *AF-CLIP: Zero-Shot Anomaly Detection via Anomaly-Focused CLIP Adaptation*, ACM MM 2025, pp. 4846-4855 ([doi 10.1145/3746027.3755635](https://doi.org/10.1145/3746027.3755635)). Official code: [Faustinaqq/AF-CLIP](https://github.com/Faustinaqq/AF-CLIP), commit `bb7edec4128a76f29cb573cd3002538bf250b2fe`, **no licence file** (hence nothing of it is stored here; see `scripts/fetch_upstream.sh`).

## What was run
The authors' unmodified `main.py` with their released prompts and adaptors (SHA-256 in `provenance/checkpoints.sha256`); nothing was re-trained.
- **Zero-shot (paper Table 1, industrial part):** weights trained on MVTec AD tested on VisA, BTAD, DTD-Synthetic and DAGM; weights trained on VisA tested on MVTec AD. One run, the code's default seed 122.
- **Few-shot (paper Table 2, AF-CLIP+):** 1, 2 and 4 reference images on MVTec AD and VisA, seeds 1 to 5: 30 runs.

Exact commands: `results/commands.tsv`. Logs: `results/logs/<run>/`. Parsed values: `results/metrics.json`.

## Results
The full table (44 values) is in the README and in [tables/summary.csv](tables/summary.csv).
- **Zero-shot:** all 20 values are within 0.10 points of the paper.
- **Few-shot:** all 24 means are within one standard deviation of the paper. The largest differences are VisA 4-shot image AUROC (+0.75) and MVTec AD 2-shot image AUROC (-0.74).
- **Against the authors' own logs:** the official repository ships the zero-shot logs next to the weights. All 57 rows (52 categories and 5 averages, 399 values) agree with this re-run to 0.000002 on the 0-1 scale (`scripts/compare_with_authors_log.py`, output in [logs/compare_with_authors_log.log](../logs/compare_with_authors_log.log)).

![](../figures/results.png)

## Why the few-shot numbers are not identical
The authors' `test.sh` passes `--seed -1`, which draws a random seed for each run, so the reference images behind the paper's few-shot table are not known. This reproduction uses the fixed seeds 1 to 5. The reference images therefore differ, and only agreement within the run-to-run spread can be expected.

## Deviations from the paper's setup (all listed)
1. **Seeds.** Few-shot uses seeds 1 to 5 instead of random ones (see above).
2. **pandas.** `compute_pro` calls `DataFrame.append`, which pandas 2 removed; the launcher `run_afclip.py` supplies an equivalent.
3. **PRO speed.** The launcher replaces `compute_pro` by a faster function with the same definition; `tests/test_fast_pro.py` checks that both agree to 1e-9.
4. **Absent datasets.** `main.py` builds every dataset object at start-up. Folders that do not exist here (the medical datasets) are replaced by an inert placeholder and never evaluated.
5. **Environment.** torch 2.5.1, NumPy 2.4.4, pandas 3.0.3 on an NVIDIA A40 (`provenance/pip_freeze.txt`).
6. **Not reproduced:** the medical datasets, the ablations and training.

Nothing was tuned, and no test label was used to choose a setting.

## Earlier zero-shot run in this repository
`results/` (top level) holds an earlier zero-shot run of mine with small compatibility patches (`compat/`). It gives the same values as the re-run reported here. It also contains MVTec-LOCO, which the paper does not report and which was not repeated.

## What I learned
- Zero-shot AF-CLIP is deterministic in practice: another machine and newer libraries give the authors' logged values to six digits.
- Few-shot results depend strongly on which image is drawn. With one reference image, MVTec AD `capsule` image AUROC ranges from 72.9 to 97.3 over the five seeds, while the dataset mean ranges only from 94.2 to 95.9.
- More reference images do not remove this for every category: with four, `screw` still ranges from 70.2 to 85.8.

## Limitations I observed
- **Dataset means hide weak categories.** Zero-shot image AUROC is 68.7 on VisA `macaroni2` and 73.8 on MVTec AD `cable`; zero-shot PRO is 57.0 on MVTec AD `transistor`.
- **Few-shot table not exactly repeatable.** Because of `--seed -1` the paper's reference images cannot be recovered from the table.
- **Unlicensed upstream.** Without a licence, third parties formally have no right to reuse the authors' code; this repository therefore only fetches it.
