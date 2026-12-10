#!/usr/bin/env bash
# Colab GPU with the project's setup completed, model cached, Drive mounted,
# and OPENAI_API_KEY restored. Independent seeds can run in separate runtimes.
set -euo pipefail
cd /content/CRSecPO
export CRSECPO_DEFER_VALIDATION=1 CRSECPO_VALIDATION_FINAL_ONLY=0
root=/content/drive/MyDrive/crsecpo_out
if (( $# == 0 )); then set -- 839725610 850777277 1623234479 1818662948; fi
for seed in "$@"; do
  SEED="$seed" bash scripts/experiment/07_validate_checkpoints.sh "$root" --v0-only
done
