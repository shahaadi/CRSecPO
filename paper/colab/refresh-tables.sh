#!/usr/bin/env bash
# Run after all desired backfills finish. Extra options are forwarded verbatim.
set -euo pipefail
cd /content/CRSecPO
results=/content/crsecpo_paper_inputs
native="/content/native_selection/selection_record.json"
fixed="/content/fixed_selection/selection_record.json"
for record in "$native" "$fixed"; do
  [[ -s "$record" ]] || { echo "Restore the original selection record: $record" >&2; exit 1; }
done
bash scripts/analysis/sync_relevant.sh /content/drive/MyDrive/crsecpo_out "$results"
python scripts/analysis/paper_analysis.py --root "$results" \
  --out /content/crsecpo_paper_refreshed --selection-record "$native" "$fixed" "$@"
