#!/usr/bin/env bash
# Stage 2: freeze ONE balanced 50/50 (safe vs harmful) training set from the
# generated pairs. harmful = harmful_benign_framing; everything else is benign.
# This is the frozen common selection every arm trains on.
#
# Validation pairs stay in their own export and never enter this selection.
set -euo pipefail
# Capture the script dir before config.sh changes the working directory.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/config.sh"

echo "== Stage 2: freeze balanced train selection =="
python "${SCRIPT_DIR}/_make_train_config.py"

# Idempotent: a frozen selection already here is the one every arm trains on; keep it.
if [ -s "${FROZEN_DIR}/train_pairs.jsonl" ]; then
  echo "frozen balanced set already present: ${FROZEN_DIR}/train_pairs.jsonl; skipping freeze"
  exit 0
fi

FREEZE_INPUT="${PAIRS_DIR}/train_pairs.jsonl"
if [ ! -s "${FREEZE_INPUT}" ]; then
  echo "ERROR: ${FREEZE_INPUT} is missing. Run bash 01_generate_pairs.sh first." >&2
  exit 1
fi
echo "freezing from: ${FREEZE_INPUT}"

# --freeze-pairs reads config.data_file; we override it to the pair export.
python -m secpo.crsecpo.training \
  --config "${CFG_DIR}/train_experiment.json" \
  --freeze-pairs \
  --data-file "${FREEZE_INPUT}" \
  --output-dir "${FROZEN_DIR}" \
  --pair-limit "${PAIR_LIMIT}" \
  --benign-fraction "${BENIGN_FRACTION:-0.5}"

backup_work
echo "Frozen balanced set: ${FROZEN_DIR}/train_pairs.jsonl (+ selection_manifest.json)"
