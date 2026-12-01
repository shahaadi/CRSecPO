#!/usr/bin/env bash
# Stage 2: freeze one training set with the configured safe/harmful mix from the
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

# A Drive disconnect can copy the pairs before their manifest or audit. Only
# reuse a frozen selection when all three artifacts describe the same bytes.
if [ -d "$FROZEN_DIR" ] && python - "$FROZEN_DIR" "$PAIRS_DIR/train_pairs.jsonl" "$CFG_DIR/train_experiment.json" "$PAIR_LIMIT" "$BENIGN_FRACTION" <<'PYTHON'
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from secpo.crsecpo.collection_exports import collection_manifest_path
from secpo.crsecpo.inference import ModelSpec
from secpo.crsecpo.json_io import logical_jsonl_sha256
from secpo.crsecpo.shared_generations import frozen_pair_model

directory = Path(sys.argv[1])
try:
    manifest = json.loads((directory / "selection_manifest.json").read_text())
    config = json.loads(Path(sys.argv[3]).read_text())
    expected = ModelSpec.from_training_config(SimpleNamespace(**config)).to_dict()
    collection = collection_manifest_path(Path(sys.argv[2]))
    if collection.is_file() and json.loads(collection.read_text()).get("model") not in (None, expected):
        # Moving the previous selection would not make this input usable.
        print("Pair collection uses a different model or tokenizer. Generate pairs for the configured pins.",
              file=sys.stderr)
        sys.exit(3)
    valid = (manifest.get("selection_seed", manifest["seed"]) == config["seed"]
             and all(manifest.get(key) == config.get(key) for key in ("tokenizer_id", "tokenizer_revision"))
             and manifest["pair_limit"] == int(sys.argv[4])
             and manifest.get("benign_fraction", 0.5) == float(sys.argv[5])
             and manifest["max_length"] == config["max_length"]
             and manifest["max_prompt_length"] == config.get("max_prompt_length")
             and manifest["input_sha256"] == logical_jsonl_sha256(sys.argv[2])
             and manifest["schema_version"] == "crsecpo-selection-v1"
             and logical_jsonl_sha256(directory / "train_pairs.jsonl") == manifest["output_sha256"]
             and logical_jsonl_sha256(directory / "selection_audit.jsonl") == manifest["audit_sha256"]
             and frozen_pair_model(directory / "train_pairs.jsonl") == expected)
except (ValueError, KeyError, TypeError, OSError, EOFError):
    valid = False
sys.exit(0 if valid else 1)
PYTHON
then
  echo "Verified frozen selection; skipping freeze."
  exit 0
elif [ "$?" -eq 3 ]; then
  exit 1
fi

FREEZE_INPUT="${PAIRS_DIR}/train_pairs.jsonl"
if [ ! -s "${FREEZE_INPUT}" ] && [ ! -s "${FREEZE_INPUT}.gz" ]; then
  echo "ERROR: ${FREEZE_INPUT} is missing. Run bash 01_generate_pairs.sh first." >&2
  exit 1
fi
echo "freezing from: ${FREEZE_INPUT}"

# --freeze-pairs reads config.data_file; we override it to the pair export.
python -m secpo.crsecpo.training \
  --config "${CFG_DIR}/train_experiment.json" \
  --freeze-pairs --replace-frozen-selection \
  --data-file "${FREEZE_INPUT}" \
  --output-dir "${FROZEN_DIR}" \
  --pair-limit "${PAIR_LIMIT}" \
  --benign-fraction "${BENIGN_FRACTION:-0.5}"

if [ "${CRSECPO_BACKUP_ON_MARK:-0}" != 1 ]; then backup_work; fi
echo "Frozen balanced set: ${FROZEN_DIR}/train_pairs.jsonl (+ selection_manifest.json)"
