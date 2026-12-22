#!/usr/bin/env bash
# Reproduce AF-CLIP's zero-/few-shot protocol (Tab. 1 industrial part and Tab. 2 of the paper).
#   Zero-shot : weights trained on MVTec AD -> test VisA, BTAD, DTD-Synthetic, DAGM; weights trained on VisA -> test MVTec AD.
#   Few-shot  : 1/2/4 shots on MVTec AD (VisA-trained weights) and VisA (MVTec-trained weights); 5 repetitions.
# The authors' test.sh uses --seed -1 (a random seed drawn per run and not recorded). Here the five repetitions use
# the fixed seeds 1..5 so that the runs can be repeated exactly; this is a deliberate, documented deviation.
#
#   GPU=0 CODE=./code DATA=./data OUT=reproduction/results bash reproduction/scripts/run_reproduction.sh
set -u
GPU=${GPU:-0}; CODE=${CODE:-code}; DATA=${DATA:-data}; OUT=${OUT:-reproduction/results}; PY=${PY:-python}
WORKDIR=$(pwd)
mkdir -p "$OUT/logs" "$OUT/raw"
COMMIT=$(git -C "$CODE" rev-parse HEAD 2>/dev/null || echo unknown)
LAUNCH="$WORKDIR/reproduction/run_afclip.py"

run_one () {  # name train_dataset fewshot seed test_datasets...
  local name=$1 trd=$2 shot=$3 seed=$4; shift 4
  local logdir=$WORKDIR/$OUT/logs/$name
  [ -s "$logdir/${trd}_${shot}_s${seed}.txt" ] && grep -q "Average" "$logdir/${trd}_${shot}_s${seed}.txt" && { echo "skip $name"; return; }
  local cmd="CUDA_VISIBLE_DEVICES=$GPU $PY $LAUNCH --code $CODE -- --log_dir $logdir --dataset $trd --test_dataset $* --weight ./weight --data_dir $WORKDIR/$DATA --fewshot $shot --seed $seed"
  echo "$(date -u +%FT%TZ)	$COMMIT	$cmd" >> "$OUT/commands.tsv"
  eval "$cmd" > "$OUT/raw/$name.out" 2>&1
}

# ZERO=1 runs the zero-shot part; UNITS / SEEDS select the few-shot repetitions, so that several workers can share one GPU.
ZERO=${ZERO:-1}; SEEDS=${SEEDS:-"1 2 3 4 5"}
if [ "$ZERO" = 1 ]; then
  run_one zeroshot_mvtecweights mvtec 0 122 visa btad dtd dagm
  run_one zeroshot_visaweights  visa  0 122 mvtec
fi
# UNITS="shot:seed ..." selects the few-shot repetitions this worker runs (default: all 15 = 3 shots x seeds 1..5).
UNITS=${UNITS:-$(for shot in 1 2 4; do for seed in $SEEDS; do printf "%s:%s " $shot $seed; done; done)}
for u in $UNITS; do
  shot=${u%%:*}; seed=${u##*:}
  run_one fewshot${shot}_visa_seed${seed}   mvtec $shot $seed visa
  run_one fewshot${shot}_mvtec_seed${seed}  visa  $shot $seed mvtec
done
echo ALL_DONE
