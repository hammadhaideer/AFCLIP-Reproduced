#!/usr/bin/env bash
# Build the directory layout AF-CLIP's loaders expect, as symlinks only (no image is copied).
#   usage: bash reproduction/scripts/prepare_data.sh MVTEC VISA BTAD DTD_SYNTHETIC DAGM OUT
# MVTEC: MVTec AD root;  VISA: VisA root containing split_csv/1cls.csv;  BTAD: folder with 01 02 03;
# DTD_SYNTHETIC: folder with the DTD-Synthetic categories;  DAGM: folder with Class1..Class10.
set -euo pipefail
MVTEC=$(realpath "$1"); VISA=$(realpath "$2"); BTAD=$(realpath "$3"); DTD=$(realpath "$4"); DAGM=$(realpath "$5"); OUT=$6
mkdir -p "$OUT"
ln -sfn "$MVTEC" "$OUT/mvtec"; ln -sfn "$VISA" "$OUT/visa"; ln -sfn "$BTAD" "$OUT/btad"
ln -sfn "$DTD" "$OUT/DTD-Synthetic"; ln -sfn "$DAGM" "$OUT/DAGM_KaggleUpload"
ls -l "$OUT"
