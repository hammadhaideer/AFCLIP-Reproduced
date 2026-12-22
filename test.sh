#!/usr/bin/env bash
# Reproduce the AF-CLIP evaluation protocol (paper Tab. 1 industrial part, Tab. 2). Needs ./code (fetch_upstream.sh) and ./data.
GPU=${GPU:-0} CODE=${CODE:-./code} DATA=${DATA:-./data} bash reproduction/scripts/run_reproduction.sh
