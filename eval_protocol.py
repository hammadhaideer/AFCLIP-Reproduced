"""Common evaluation entry point of the *-Reproduced repositories (AF-CLIP, ACM MM 2025).

Runs the frozen official AF-CLIP inference (clip_model.detect_forward of the authors' code, evaluation_pixel post-processing) on a folder of query images:
  out_dir/scores.csv        filename,image_score       (higher = more anomalous)
  out_dir/maps/<stem>.npy   float16 anomaly map        (higher = more anomalous; the caller resizes it)
  out_dir/run_info.json     method, official repo + commit, checkpoint SHA-256, image size, shots, seed, versions, wall-clock time

--shots 0 = zero-shot (trained prompts + adaptor only, --ref_dir ignored). --shots K>0 = AF-CLIP+: the K reference images of --ref_dir (drawn with the seed
if the folder holds more) fill the training-free memory bank, as in the paper (K <= 8 is stored in one batch, as in the authors' loop).
--category is unused: AF-CLIP's learned prompts ('without/with defect.') take no class name. Queries are scored independently.
Frozen released weights only; no tuning; labels/masks are never read. The official code (no licence, not redistributed here) is fetched into ./code
by reproduction/scripts/fetch_upstream.sh.

example:
  python eval_protocol.py --ref_dir R --query_dir Q --out_dir out --category screw --shots 1 --seed 122 --device cuda:0 --img_size 518
"""
import argparse, csv, hashlib, json, os, random, subprocess, sys, time
from types import SimpleNamespace

ap = argparse.ArgumentParser()
ap.add_argument("--ref_dir", default=None); ap.add_argument("--query_dir", required=True); ap.add_argument("--out_dir", required=True)
ap.add_argument("--category", default="", help="unused"); ap.add_argument("--shots", type=int, default=0)
ap.add_argument("--seed", type=int, default=122); ap.add_argument("--device", default="cuda:0")
ap.add_argument("--img_size", type=int, default=518, help="native size of the method")
ap.add_argument("--weights", choices=["mvtec", "visa"], default="mvtec", help="released weights trained on this dataset; pick the one NOT trained on the data you evaluate")
ap.add_argument("--code", default=os.environ.get("AFCLIP_CODE", "code"), help="official code (reproduction/scripts/fetch_upstream.sh)")
a = ap.parse_args()
t0 = time.time()
code = os.path.abspath(a.code)
query_dir, out_dir = os.path.abspath(a.query_dir), os.path.abspath(a.out_dir)
ref_dir = os.path.abspath(a.ref_dir) if a.ref_dir else None
os.chdir(code); sys.path.insert(0, code)

import numpy as np, torch, torch.nn.functional as F
from PIL import Image
from scipy.ndimage import gaussian_filter
from torchvision import transforms
from clip.clip import load, tokenize

sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
def git(*x):
    try: return subprocess.check_output(["git", "-C", code, *x], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception: return "unknown"

random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
device = a.device if torch.cuda.is_available() else "cpu"
if device.startswith("cuda"):
    torch.cuda.set_device(torch.device(device))
args = SimpleNamespace(clip_download_dir="./download/clip/", model="ViT-L/14@336px", alpha=0.1, prompt_len=12, fewshot=a.shots, img_size=a.img_size,
                       feature_layers=[6, 12, 18, 24], memory_layers=[6, 12, 18, 24], batch_size=8, suffix="defect", seed=a.seed)  # defaults of the authors' main.py
clip_model, tf = load(name=args.model, jit=False, device=device, download_root=args.clip_download_dir)
tf.transforms[0] = transforms.Resize(size=(a.img_size, a.img_size), interpolation=transforms.InterpolationMode.BICUBIC)
tf.transforms[1] = transforms.CenterCrop(size=(a.img_size, a.img_size))
clip_model.eval()
for p in clip_model.parameters():
    p.requires_grad_(False)
clip_model = clip_model.to(device)
clip_model.insert(args=args, tokenizer=tokenize, device=device)
wp, wa = (os.path.join(code, "weight", f"{a.weights}_{k}.pt") for k in ("prompt", "adaptor"))
clip_model.state_prompt_embedding = torch.load(wp, weights_only=False, map_location=device)
clip_model.adaptor = torch.load(wa, weights_only=False, map_location=device)
load_img = lambda p: tf(Image.open(p).convert("RGB"))
exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

refs = []
if a.shots > 0:
    refs = sorted(f for f in os.listdir(ref_dir) if f.lower().endswith(exts))
    if len(refs) < a.shots:
        sys.exit(f"--shots {a.shots} but only {len(refs)} reference images in {ref_dir}")
    if a.shots > 8:
        sys.exit("--shots > 8 is not supported (the authors' memory bank is filled from a single batch)")
    refs = sorted(random.Random(a.seed).sample(refs, a.shots)) if len(refs) > a.shots else refs
    with torch.no_grad():
        clip_model.store_memory(torch.stack([load_img(os.path.join(ref_dir, f)) for f in refs]).to(device), args)

names = sorted(f for f in os.listdir(query_dir) if f.lower().endswith(exts))
if not names:
    sys.exit(f"no images in {query_dir}")
os.makedirs(os.path.join(out_dir, "maps"), exist_ok=True)
rows = []
with torch.no_grad():
    for i in range(0, len(names), 8):
        batch = names[i:i + 8]
        x = torch.stack([load_img(os.path.join(query_dir, f)) for f in batch]).to(device)
        labels, masks = clip_model.detect_forward(x, args)
        masks = F.interpolate(masks, size=(x.size(-2), x.size(-1)), mode="bilinear").cpu().numpy()
        masks = np.stack([gaussian_filter(m, sigma=4) for m in masks])
        for f, m, s in zip(batch, masks, labels.cpu().numpy()):
            np.save(os.path.join(out_dir, "maps", os.path.splitext(f)[0] + ".npy"), m.squeeze().astype(np.float16))
            rows.append((f, float(s)))
rows.sort()
with open(os.path.join(out_dir, "scores.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["filename", "image_score"]); w.writerows(rows)
json.dump({"method": "AF-CLIP (ACM MM 2025)", "official_repo": "https://github.com/Faustinaqq/AF-CLIP", "official_commit": git("rev-parse", "HEAD"),
           "checkpoints": {os.path.basename(wp): sha(wp), os.path.basename(wa): sha(wa)}, "img_size": a.img_size, "shots": a.shots, "ref_images": refs,
           "seed": a.seed, "n_queries": len(rows), "device": a.device, "torch": torch.__version__, "cuda": torch.version.cuda, "pixel_maps": True,
           "wall_clock_seconds": round(time.time() - t0, 1)}, open(os.path.join(out_dir, "run_info.json"), "w"), indent=1)
print(f"wrote {len(rows)} scores and maps to {out_dir}")
