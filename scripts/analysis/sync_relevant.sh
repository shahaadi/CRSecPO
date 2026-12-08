#!/usr/bin/env bash
# Copy a published sweep for paper analysis. Usage: sync_relevant.sh SRC_ROOT DST_ROOT
set -euo pipefail

if [ "$#" -ne 2 ]; then
  echo 'Usage: sync_relevant.sh SRC_ROOT DST_ROOT' >&2
  exit 2
fi

SRC=$(cd -- "$1" && pwd -P)
DST=$(python3 - "$2" <<'PY'
from pathlib import Path
import sys
print(Path(sys.argv[1]).resolve())
PY
)
case "$DST/" in "$SRC/"* ) echo 'Destination must be outside the source tree.' >&2; exit 1 ;; esac
case "$SRC/" in "$DST/"* ) echo 'Source must be outside the destination tree.' >&2; exit 1 ;; esac
mkdir -p -- "$DST"

# Preserve relative publication views and their version stores. The readers use
# readlink(current) to verify the committed generation. Drive mirrors may also
# publish these records as ordinary files, gzip archives or journal chunks.
# Keep collection exports, freeze audits, training manifests and loss traces.
rsync -rltm --safe-links --checksum \
  --exclude='*.safetensors' \
  --exclude='*.bin' \
  --exclude='*.pt' \
  --exclude='*.pth' \
  --exclude='*.model' \
  --exclude='*.ckpt' \
  --exclude='tokenizer.json' \
  --exclude='tokenizer-*.json' \
  --exclude='pytorch_model*' \
  --exclude='*.tar.xz' \
  --exclude='.crsecpo-staging-*/' \
  "$SRC/" "$DST/"

echo "Copied analysis inputs to $DST"
