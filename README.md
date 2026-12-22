# AFCLIP-Reproduced: AF-CLIP: Zero-Shot Anomaly Detection via Anomaly-Focused CLIP Adaptation

**Reproduction** of the paper [AF-CLIP: Zero-Shot Anomaly Detection via Anomaly-Focused CLIP Adaptation](https://arxiv.org/abs/2507.19949) (ACM MM 2025, [doi 10.1145/3746027.3755635](https://doi.org/10.1145/3746027.3755635)). This is **not** the official implementation. Official code: [Faustinaqq/AF-CLIP](https://github.com/Faustinaqq/AF-CLIP).

**No authors' code or weights are stored here.** The official repository has no licence file, so its code and weights cannot be redistributed. This repository contains only the reproduction layer (`reproduction/`: launcher, scripts, logs, tables, report). [reproduction/scripts/fetch_upstream.sh](reproduction/scripts/fetch_upstream.sh) downloads the official code at the exact commit used (`bb7edec4128a76f29cb573cd3002538bf250b2fe`).

## Introduction
AF-CLIP adapts a frozen CLIP ViT-L/14@336px for anomaly detection with learnable prompts and a small visual adaptor that aggregates neighbouring patch features, so that local anomalies are emphasised. A training-free memory bank of a few normal images extends it to few-shot detection (AF-CLIP+). A model trained on one industrial dataset is applied to other datasets without further training.

In this reproduction only the evaluation protocol is re-run: the authors' released prompts and adaptors are evaluated, nothing is re-trained. Status: **in progress** - the full re-run is under way on a GPU server; results, figure and report are added step by step as runs finish.

![](figures/results.png)

## Reproduction results (paper vs reproduced)
_Pending: the table is filled in from the re-run logs once all runs are finished. No number is shown until it comes from a run._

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
