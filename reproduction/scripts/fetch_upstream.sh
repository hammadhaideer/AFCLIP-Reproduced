#!/usr/bin/env bash
# AF-CLIP's official repository carries no licence file, so its code and weights are NOT redistributed here.
# This script downloads the official code (and the authors' released weights, which live in the same repo)
# at the exact commit used for the reproduction.   usage: bash reproduction/scripts/fetch_upstream.sh [dest]
set -euo pipefail
DEST=${1:-code}
COMMIT=bb7edec4128a76f29cb573cd3002538bf250b2fe
git clone https://github.com/Faustinaqq/AF-CLIP.git "$DEST"
git -C "$DEST" checkout --quiet "$COMMIT"
echo "AF-CLIP checked out at $(git -C "$DEST" rev-parse HEAD) in $DEST"
sha256sum "$DEST"/weight/*.pt | sed "s#$DEST/##"
