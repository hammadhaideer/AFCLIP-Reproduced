# AFCLIP-Reproduced: AF-CLIP: Zero-Shot Anomaly Detection via Anomaly-Focused CLIP Adaptation

**Reproduction** of the paper [AF-CLIP: Zero-Shot Anomaly Detection via Anomaly-Focused CLIP Adaptation](https://arxiv.org/abs/2507.19949) (ACM MM 2025, [doi 10.1145/3746027.3755635](https://doi.org/10.1145/3746027.3755635)). This is **not** the official implementation. Official code: [Faustinaqq/AF-CLIP](https://github.com/Faustinaqq/AF-CLIP).

**No authors' code or weights are stored here.** The official repository has no licence file, so its code and weights cannot be redistributed. This repository contains only the reproduction layer (`reproduction/`: launcher, scripts, logs, tables, report). [reproduction/scripts/fetch_upstream.sh](reproduction/scripts/fetch_upstream.sh) downloads the official code at the exact commit used (`bb7edec4128a76f29cb573cd3002538bf250b2fe`).

## Introduction
AF-CLIP adapts a frozen CLIP ViT-L/14@336px for anomaly detection with learnable prompts and a small visual adaptor that aggregates neighbouring patch features, so that local anomalies are emphasised. A training-free memory bank of a few normal images extends it to few-shot detection (AF-CLIP+). A model trained on one industrial dataset is applied to other datasets without further training.

In this reproduction only the evaluation protocol is re-run: the authors' released prompts and adaptors are evaluated, nothing is re-trained. Status: **reproduced** (all 20 zero-shot values within 0.1 points of the paper; all 24 few-shot values within one standard deviation of the paper).

![](figures/results.png)

## Reproduction results (paper vs reproduced)
| Dataset | Metric | Shots | Paper | Reproduced (mean ± std over seeds) | Diff |
|---|---|---|---|---|---|
| MVTec AD | I-AUROC | 0 | 92.9 | 92.92 | +0.02 |
| MVTec AD | I-AP | 0 | 96.8 | 96.75 | -0.05 |
| MVTec AD | P-AUROC | 0 | 92.3 | 92.34 | +0.04 |
| MVTec AD | P-PRO | 0 | 85.7 | 85.65 | -0.05 |
| VisA | I-AUROC | 0 | 88.5 | 88.48 | -0.02 |
| VisA | I-AP | 0 | 90.0 | 89.90 | -0.10 |
| VisA | P-AUROC | 0 | 96.2 | 96.25 | +0.05 |
| VisA | P-PRO | 0 | 88.7 | 88.72 | +0.02 |
| BTAD | I-AUROC | 0 | 94.3 | 94.33 | +0.03 |
| BTAD | I-AP | 0 | 95.2 | 95.26 | +0.06 |
| BTAD | P-AUROC | 0 | 94.4 | 94.41 | +0.01 |
| BTAD | P-PRO | 0 | 78.3 | 78.38 | +0.08 |
| DAGM | I-AUROC | 0 | 98.7 | 98.66 | -0.04 |
| DAGM | I-AP | 0 | 94.6 | 94.61 | +0.01 |
| DAGM | P-AUROC | 0 | 97.1 | 97.13 | +0.03 |
| DAGM | P-PRO | 0 | 93.1 | 93.10 | +0.00 |
| DTD-Synthetic | I-AUROC | 0 | 97.9 | 97.94 | +0.04 |
| DTD-Synthetic | I-AP | 0 | 99.1 | 99.15 | +0.05 |
| DTD-Synthetic | P-AUROC | 0 | 98.6 | 98.57 | -0.03 |
| DTD-Synthetic | P-PRO | 0 | 93.8 | 93.82 | +0.02 |
| MVTec AD | I-AUROC | 1 | 95.5 ± 1.3 | 95.27 ± 0.82 | -0.23 |
| MVTec AD | I-AP | 1 | 98.0 ± 0.5 | 97.84 ± 0.37 | -0.16 |
| MVTec AD | P-AUROC | 1 | 96.8 ± 0.4 | 96.90 ± 0.10 | +0.10 |
| MVTec AD | P-PRO | 1 | 92.6 ± 0.8 | 92.17 ± 0.24 | -0.43 |
| MVTec AD | I-AUROC | 2 | 96.5 ± 1.3 | 95.76 ± 0.71 | -0.74 |
| MVTec AD | I-AP | 2 | 98.4 ± 0.5 | 98.07 ± 0.31 | -0.33 |
| MVTec AD | P-AUROC | 2 | 97.1 ± 0.3 | 97.24 ± 0.09 | +0.14 |
| MVTec AD | P-PRO | 2 | 93.1 ± 0.7 | 92.75 ± 0.16 | -0.35 |
| MVTec AD | I-AUROC | 4 | 97.2 ± 0.9 | 97.42 ± 0.39 | +0.22 |
| MVTec AD | I-AP | 4 | 98.6 ± 0.5 | 98.71 ± 0.10 | +0.11 |
| MVTec AD | P-AUROC | 4 | 97.6 ± 0.2 | 97.65 ± 0.09 | +0.05 |
| MVTec AD | P-PRO | 4 | 93.8 ± 0.6 | 93.76 ± 0.15 | -0.04 |
| VisA | I-AUROC | 1 | 90.5 ± 2.1 | 91.00 ± 0.51 | +0.50 |
| VisA | I-AP | 1 | 91.2 ± 1.8 | 91.73 ± 0.59 | +0.53 |
| VisA | P-AUROC | 1 | 98.2 ± 0.1 | 98.28 ± 0.05 | +0.08 |
| VisA | P-PRO | 1 | 92.5 ± 0.7 | 92.20 ± 0.32 | -0.30 |
| VisA | I-AUROC | 2 | 91.2 ± 1.4 | 91.52 ± 0.58 | +0.32 |
| VisA | I-AP | 2 | 91.9 ± 1.4 | 91.96 ± 0.72 | +0.06 |
| VisA | P-AUROC | 2 | 98.4 ± 0.1 | 98.42 ± 0.03 | +0.02 |
| VisA | P-PRO | 2 | 92.9 ± 0.4 | 92.90 ± 0.24 | +0.00 |
| VisA | I-AUROC | 4 | 92.2 ± 1.3 | 92.95 ± 0.35 | +0.75 |
| VisA | I-AP | 4 | 92.5 ± 1.2 | 93.23 ± 0.41 | +0.73 |
| VisA | P-AUROC | 4 | 98.5 ± 0.1 | 98.55 ± 0.03 | +0.05 |
| VisA | P-PRO | 4 | 93.4 ± 0.5 | 93.35 ± 0.21 | -0.05 |

Zero-shot is one deterministic run (paper Table 1); few-shot is the mean over seeds 1 to 5 (paper Table 2). All values in %. The zero-shot values also agree with the logs the authors ship with their weights, for every category, to 0.000002 on the 0-1 scale. The few-shot reference images of the paper are not known (the authors use random seeds), so those rows can only agree within the run-to-run spread; all of them are within one standard deviation of the paper.

Run records, per-run values and every deviation from the paper's setup are in [reproduction/REPRODUCTION.md](reproduction/REPRODUCTION.md).

## Running AF-CLIP (reproduced)

### Environment Installation
Clone this repository and fetch the official code (pinned commit):
```
git clone https://github.com/hammadhaideer/AFCLIP-Reproduced.git
cd AFCLIP-Reproduced
bash reproduction/scripts/fetch_upstream.sh code
```

Install the required packages (the authors give no requirements file; the versions used are in [reproduction/provenance/pip_freeze.txt](reproduction/provenance/pip_freeze.txt)):
```
pip install -r reproduction/requirements.txt
```

### Prepare pretrained checkpoints
The authors' prompts and adaptors (`mvtec_*.pt`, `visa_*.pt`) are in the official repository's `weight/` directory and arrive with the fetch script above; SHA-256 in [reproduction/provenance/checkpoints.sha256](reproduction/provenance/checkpoints.sha256). The OpenAI CLIP `ViT-L-14-336px.pt` goes to `code/download/clip/` (SHA-256 `3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02`).

### Prepare data

#### MVTec AD
- Download and extract [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad)

#### VisA
- Download and extract [VisA](https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar) with the official `split_csv/1cls.csv` ([instructions](https://github.com/amazon-science/spot-diff?tab=readme-ov-file#data-preparation))

#### BTAD, DTD-Synthetic, DAGM
- [BTAD](https://github.com/pankajmishra000/VT-ADL), [DTD-Synthetic](https://drive.google.com/drive/folders/10OyPzvI3H6llCZBxKxFlKWt1Pw1tkMK1) and [DAGM](https://conferences.mpi-inf.mpg.de/dagm/2007/prizes.html) in the layout described by the authors

The medical datasets of the paper were not available to this reproduction and are not reproduced.

Then run
```
bash reproduction/scripts/prepare_data.sh /path/MVTec-AD /path/VisA /path/BTAD /path/DTD-Synthetic /path/DAGM data
```
which creates the layout the authors' loaders expect as symlinks (no image is copied).

#### Data format
The prepared data format should be as follows
```
data
├── mvtec
    ├── bottle
    ├── cable
    ├── ...
├── visa
    ├── candle
    ├── capsules
    ├── ...
    ├── split_csv
├── btad
    ├── 01
    ├── 02
    ├── 03
├── DTD-Synthetic
    ├── Blotchy_099
    ├── ...
├── DAGM_KaggleUpload
    ├── Class1
    ├── ...
```

### Run the test script
```
bash test.sh
```
Zero-shot: weights trained on MVTec AD are tested on VisA, BTAD, DTD-Synthetic and DAGM; weights trained on VisA are tested on MVTec AD. Few-shot: 1/2/4 shots, five repetitions (seeds 1 to 5), MVTec AD with VisA-trained weights and VisA with MVTec-trained weights. Afterwards
```
python reproduction/scripts/parse_logs.py
python reproduction/scripts/make_figure.py
```
aggregate the logs into `reproduction/tables/summary.csv` and `figures/results.png`.

## Common evaluation interface
`eval_protocol.py` scores any folder of query images with the frozen released AF-CLIP weights (official code fetched into `./code`):
```
python eval_protocol.py --ref_dir <ref folder> --query_dir <query folder> --out_dir <out folder> \
    --category <name> --shots 1 --seed 122 --device cuda:0 --img_size 518
```
`--shots 0` is zero-shot (`--ref_dir` ignored); `--shots K` (1 to 8) fills the training-free memory bank with K reference images from `--ref_dir` (drawn with the seed if the folder holds more), i.e. AF-CLIP+. `--category` is accepted for the common interface and unused (the learned prompts take no class name). `--weights {mvtec,visa}` selects the released weights (default `mvtec`; use `visa` when you evaluate on MVTec AD). Queries are scored independently; labels and masks are never read.

Output listing:
```
out/
├── scores.csv      filename,image_score   (higher = more anomalous)
├── maps/<stem>.npy float16 anomaly map, 518x518, higher = more anomalous
└── run_info.json   method, official repo + commit, checkpoint SHA-256, image size, shots, seed, torch/cuda versions, wall-clock time
```
Pixel maps: **yes**. Tests: `python tests/smoke_test.py --mvtec <MVTec AD root>` (1 category, 2 reference images, 10 queries, finite scores, anomalous > normal on average for 2-shot and 0-shot, same seed twice gives identical scores); the committed log is [logs/smoke_test.log](logs/smoke_test.log).

## Citation:
If you found AF-CLIP useful, please cite the original paper (this repository only reproduces it):
```
@inproceedings{fang2025afclip,
  title     = {AF-CLIP: Zero-Shot Anomaly Detection via Anomaly-Focused CLIP Adaptation},
  author    = {Fang, Qingqing and Lv, Wenxi and Su, Qinliang},
  booktitle = {Proceedings of the 33rd ACM International Conference on Multimedia (MM '25)},
  pages     = {4846--4855},
  year      = {2025},
  doi       = {10.1145/3746027.3755635}
}
```

## Acknowledgement
All credit for the method, code and weights goes to the authors of AF-CLIP ([Faustinaqq/AF-CLIP](https://github.com/Faustinaqq/AF-CLIP)). The README structure follows [UniVAD](https://github.com/FantasticGNU/UniVAD).
