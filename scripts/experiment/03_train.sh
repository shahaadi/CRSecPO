#!/usr/bin/env bash
# Stage 3: train the three comparable arms on the SAME frozen pairs.
#   sft     - supervised on the chosen answer
#   dpo     - ordinary DPO (reference = plain prompt)
#   crsecpo - benign-reference SecPO (reference = rubric/combined prompt)
# base is NOT trained; it is the frozen model, evaluated directly in stage 4.
#
# All three use the SAME config (only --method differs) so they stay comparable.
# Full-epoch training: each arm trains one epoch and keeps the end-of-epoch model
# (there is no validation-based checkpoint selection; step checkpoints exist only
# so an interrupted run can resume). An arm with a final adapter is skipped.
set -euo pipefail
# Capture the script dir before config.sh changes the working directory.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/config.sh"

echo "== Stage 3: train sft / dpo / crsecpo =="
if [ "$VALIDATION_JUDGE_STEPS" != 0 ] && [ -n "$OPENAI_JUDGE_MODEL" ] && [ -z "${OPENAI_API_KEY:-}" ]; then
  echo "Set OPENAI_API_KEY before training so periodic validation can use ${OPENAI_JUDGE_MODEL}." >&2
  exit 1
fi
python "${SCRIPT_DIR}/_make_train_config.py"

if [ -n "${DRIVE_BACKUP:-}" ]; then
  ( while true; do sleep 120; backup_work || true; done ) & SYNC_PID=$!
  trap 'kill ${SYNC_PID} 2>/dev/null || true; backup_work' EXIT
fi

train_method () {  # $1 = method; remaining args passed through (e.g. resume)
  local m="$1"; shift
  python -m secpo.crsecpo.training \
    --config "${CFG_DIR}/train_experiment.json" \
    --method "${m}" \
    --data-file "${FROZEN_DIR}/train_pairs.jsonl" \
    --output-dir "${TRAIN_OUT}/${m}" "$@"
}

for METHOD in sft dpo crsecpo; do
  OUT="${TRAIN_OUT}/${METHOD}"
  # Final adapter at the dir root means this arm already finished -> skip it.
  if [ -f "${OUT}/adapter_config.json" ] && [ -f "${OUT}/trainer_state.json" ] &&
     { [ -s "${OUT}/adapter_model.safetensors" ] || [ -s "${OUT}/adapter_model.bin" ]; }; then
    train_method "${METHOD}" --prepare
    echo "--- ${METHOD}: already complete, skipping ---"
    continue
  fi
  # Otherwise resume from the newest saved checkpoint if one exists.
  latest="$(ls -d "${OUT}"/checkpoint-* 2>/dev/null | sed 's#.*/checkpoint-##' | sort -n | tail -1 || true)"
  if [ -n "${latest}" ]; then
    echo "--- ${METHOD}: resuming from checkpoint-${latest} ---"
    train_method "${METHOD}" --resume-from-checkpoint "${OUT}/checkpoint-${latest}"
  else
    # Keep losses and judgments from interrupted runs that never saved a checkpoint.
    if [ -d "${OUT}" ]; then
      archive="$(mktemp -d "${TRAIN_OUT}/${METHOD}.interrupted.XXXXXX")"
      mv "${OUT}" "${archive}/run"
      echo "--- ${METHOD}: preserved previous progress at ${archive}/run ---"
    fi
    echo "--- ${METHOD}: training from scratch ---"
    train_method "${METHOD}"
  fi
  echo "adapter: ${OUT}"
  backup_work
done

echo "Trained adapters under ${TRAIN_OUT}/{sft,dpo,crsecpo}."
