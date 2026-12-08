#!/usr/bin/env bash
# Sync ONLY the files the analysis needs from a sweep output root (e.g. the Google
# Drive mount) to a local directory. Copies result/metric/plan/loss files and
# nothing else -- no model checkpoints, optimizer states, or version stores.
# Drive is read-only here: this only pulls the listed files; it never deletes or
# prunes anything on the source.
#
#   bash scripts/analysis/sync_relevant.sh \
#     /content/drive/MyDrive/crsecpo_out /content/crsecpo_analysis_data
#
# Then point the analysis scripts at the destination:
#   python scripts/analysis/paper_analysis.py --root /content/crsecpo_analysis_data
set -euo pipefail

SRC="${1:?Usage: sync_relevant.sh SRC_ROOT DST_ROOT}"
DST="${2:?Usage: sync_relevant.sh SRC_ROOT DST_ROOT}"
SRC="${SRC%/}"; DST="${DST%/}"
[ -d "$SRC" ] || { echo "Source not found: $SRC" >&2; exit 1; }
mkdir -p "$DST"

# -m prunes empty dirs from the copy; includes select only the relevant files.
# Graded results (flat, reference, or archived), their manifests, the stage-7
# validation index, split identities, and per-update loss journals.
rsync -rtvm \
  --include='*/' \
  --include='results.jsonl' \
  --include='results.jsonl.gz' \
  --include='results.refs.json' \
  --include='results.refs.gz' \
  --include='aggregate_manifest.json' \
  --include='summary.json' \
  --include='protocol.json' \
  --include='split_identity.json' \
  --include='checkpoint_plan.json' \
  --include='final_checkpoint_plan.json' \
  --include='v0_checkpoint_plan.json' \
  --include='base_checkpoint_plan.json' \
  --include='metrics.json' \
  --include='step-*.json' \
  --exclude='*' \
  "$SRC/" "$DST/"

echo
echo "Synced relevant files only -> $DST"
du -sh "$DST" 2>/dev/null || true
