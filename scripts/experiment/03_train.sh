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
python "${SCRIPT_DIR}/_make_train_config.py"
judge_steps="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["validation_judge_steps"])' \
  "${CFG_DIR}/train_experiment.json")"
if [ "$judge_steps" != 0 ] && [ -n "$OPENAI_JUDGE_MODEL" ] && [ -z "${OPENAI_API_KEY:-}" ]; then
  echo "Set OPENAI_API_KEY before training so periodic validation can use ${OPENAI_JUDGE_MODEL}." >&2
  exit 1
fi

TOKEN_CACHE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/crsecpo-tokens.XXXXXX")"
export CRSECPO_TOKEN_CACHE="$TOKEN_CACHE_DIR/tokens.sqlite"
SYNC_PID="" GRADE_PID=""
unset CRSECPO_VALIDATION_GRADE_QUEUE
cleanup_training() {
  if [ -n "$GRADE_PID" ]; then
    kill "$GRADE_PID" 2>/dev/null || true
    wait "$GRADE_PID" 2>/dev/null || true
  fi
  if [ -n "${CRSECPO_VALIDATION_GRADE_QUEUE:-}" ]; then
    if [ -z "${CRSECPO_VARIANT_GRADE_QUEUE:-}" ]; then rm -rf "$CRSECPO_VALIDATION_GRADE_QUEUE"; fi
  fi
  if [ -n "$SYNC_PID" ]; then
    stop_periodic_backup "$SYNC_PID"
  fi
  rm -rf "$TOKEN_CACHE_DIR"
  backup_work
}
trap cleanup_training EXIT
if [ "$judge_steps" != 0 ] && [ -n "${OPENAI_JUDGE_MODEL:-}" ]; then
  if [ -n "${CRSECPO_VARIANT_GRADE_QUEUE:-}" ]; then
    CRSECPO_VALIDATION_GRADE_QUEUE="$CRSECPO_VARIANT_GRADE_QUEUE"
  else
    CRSECPO_VALIDATION_GRADE_QUEUE="$(mktemp -d "${TMPDIR:-/tmp}/crsecpo-validation-grade.XXXXXX")"
    python -m secpo.crsecpo.grade_queue worker "$CRSECPO_VALIDATION_GRADE_QUEUE" --parent "$$" &
    GRADE_PID=$!
  fi
  export CRSECPO_VALIDATION_GRADE_QUEUE
fi

backup_training() {
  backup_work || return
  local arm
  for arm in sft dpo crsecpo; do
    python -m secpo.crsecpo.sweep_storage prune "$TRAIN_OUT/$arm" "$DRIVE_BACKUP/checkpoints/$arm" --live-training \
      || return
  done
}
if [ -n "${DRIVE_BACKUP:-}" ]; then
  periodic_drive_backup backup_training & SYNC_PID=$!
fi

train_method () {  # $1 = method; remaining args passed through (e.g. resume)
  local m="$1"; shift
  python -m secpo.crsecpo.training \
    --config "${CFG_DIR}/train_experiment.json" \
    --method "${m}" \
    --data-file "${FROZEN_DIR}/train_pairs.jsonl" \
    --output-dir "${TRAIN_OUT}/${m}" "$@"
}

prune_checkpoints() {
  local method="$1" backup=""
  backup_work
  if [ -n "${DRIVE_BACKUP:-}" ]; then
    backup="$DRIVE_BACKUP/checkpoints/$method"
  fi
  python -m secpo.crsecpo.sweep_storage prune "$TRAIN_OUT/$method" "$backup"
}

for METHOD in sft dpo crsecpo; do
  OUT="${TRAIN_OUT}/${METHOD}"
  latest="$(python -m secpo.crsecpo.sweep_storage resume-source "$OUT")"
  if [ "$latest" = complete ]; then
    train_method "${METHOD}" --prepare
    if [ -n "${CRSECPO_VALIDATION_GRADE_QUEUE:-}" ]; then
      python -m secpo.crsecpo.grade_queue validation-arm "$CRSECPO_VALIDATION_GRADE_QUEUE" "$OUT" \
        "${CFG_DIR}/train_experiment.json"
    fi
    echo "--- ${METHOD}: already complete, skipping ---"
    prune_checkpoints "$METHOD"
    continue
  fi
  # Otherwise resume from the newest saved checkpoint if one exists.
  if [ -n "${latest}" ]; then
    echo "--- ${METHOD}: resuming from ${latest##*/} ---"
    train_method "${METHOD}" --resume-from-checkpoint "${latest}"
  else
    # Keep losses and judgments from interrupted runs that never saved a checkpoint.
    if [ -d "${OUT}" ]; then
      archive="$(mktemp -d "${TRAIN_OUT}/${METHOD}.interrupted.XXXXXX")"
      if [ -n "${DRIVE_BACKUP:-}" ] && [ -d "$DRIVE_BACKUP/checkpoints/$METHOD" ]; then
        backup_archive="$DRIVE_BACKUP/checkpoints/${archive##*/}"
        mkdir -p "$backup_archive"
        mv "$DRIVE_BACKUP/checkpoints/$METHOD" "$backup_archive/run"
      fi
      mv "${OUT}" "${archive}/run"
      echo "--- ${METHOD}: preserved previous progress at ${archive}/run ---"
    fi
    echo "--- ${METHOD}: training from scratch ---"
    train_method "${METHOD}"
  fi
  worker_pid="${GRADE_PID:-${CRSECPO_VARIANT_GRADE_PID:-}}"
  if [ -n "$worker_pid" ] && ! kill -0 "$worker_pid" 2>/dev/null; then
    echo "Validation grade worker exited early." >&2
    exit 1
  fi
  echo "adapter: ${OUT}"
  prune_checkpoints "$METHOD"
done

if [ -n "$GRADE_PID" ]; then
  echo "Waiting for remaining validation grades."
  touch "$CRSECPO_VALIDATION_GRADE_QUEUE/finish"
  wait "$GRADE_PID"
  GRADE_PID=""
fi

echo "Trained adapters under ${TRAIN_OUT}/{sft,dpo,crsecpo}."
