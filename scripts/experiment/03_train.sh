#!/usr/bin/env bash
# Stage 3: train the three comparable arms on the SAME frozen pairs.
#   sft     - supervised on the chosen answer
#   dpo     - ordinary DPO (reference = plain prompt)
#   crsecpo - benign-reference SecPO (reference = rubric/combined prompt)
# base is NOT trained; it is the frozen model, evaluated directly in stage 4.
#
# All three use the SAME config (only --method differs) so they stay comparable.
# Full-epoch training: each arm trains one epoch and keeps the end-of-epoch model
# (there is no validation-based checkpoint selection). Step checkpoints support
# resume and post-training validation. An arm with a final adapter is skipped.
set -euo pipefail
# Capture the script dir before config.sh changes the working directory.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/config.sh"

echo "== Stage 3: train ${STUDY_ARMS[*]} =="
python "${SCRIPT_DIR}/_make_train_config.py"
judge_steps="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["validation_judge_steps"])' \
  "${CFG_DIR}/train_experiment.json")"
if [ "${CRSECPO_DEFER_VALIDATION:-0}" = 1 ]; then judge_steps=0; fi
if [ "$judge_steps" != 0 ] && [ -n "$OPENAI_JUDGE_MODEL" ] && [ -z "${OPENAI_API_KEY:-}" ]; then
  echo "Set OPENAI_API_KEY before training so periodic validation can use ${OPENAI_JUDGE_MODEL}." >&2
  exit 1
fi

TOKEN_CACHE_DIR=""
if [ -z "${CRSECPO_TOKEN_CACHE:-}" ]; then
  TOKEN_CACHE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/crsecpo-tokens.XXXXXX")"
  export CRSECPO_TOKEN_CACHE="$TOKEN_CACHE_DIR/tokens.sqlite"
fi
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
  if [ -n "$TOKEN_CACHE_DIR" ]; then rm -rf "$TOKEN_CACHE_DIR"; fi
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
  if [ "${CRSECPO_KEEP_CHECKPOINTS:-1}" = 1 ]; then return 0; fi
  local arm
  for arm in "${STUDY_ARMS[@]}"; do
    python -m secpo.crsecpo.sweep_storage prune "$TRAIN_OUT/$arm" "$DRIVE_BACKUP/checkpoints/$arm" --live-training \
      || return
  done
}
if [ -n "${DRIVE_BACKUP:-}" ]; then
  periodic_drive_backup backup_training & SYNC_PID=$!
fi

train_method () {  # $1 = arm; remaining args passed through (e.g. resume)
  local arm="$1" m="$1" config="${CFG_DIR}/train_experiment.json"; shift
  if [[ "$arm" == g[13] ]]; then m=crsecpo config="${CFG_DIR}/${arm}.json"; fi
  python -m secpo.crsecpo.training \
    --config "${config}" \
    --method "${m}" --resume-only-checkpoints \
    --data-file "${FROZEN_DIR}/train_pairs.jsonl" \
    --output-dir "${TRAIN_OUT}/${arm}" "$@"
}

prune_checkpoints() {
  local method="$1" backup=""
  backup_work
  if [ "${CRSECPO_KEEP_CHECKPOINTS:-1}" = 1 ]; then return 0; fi
  if [ -n "${DRIVE_BACKUP:-}" ]; then
    backup="$DRIVE_BACKUP/checkpoints/$method"
  fi
  python -m secpo.crsecpo.sweep_storage prune "$TRAIN_OUT/$method" "$backup"
}

finish_completed_arm() {
  local method="$1"
  if [ -n "${CRSECPO_VALIDATION_GRADE_QUEUE:-}" ]; then
    python -m secpo.crsecpo.grade_queue validation-arm "$CRSECPO_VALIDATION_GRADE_QUEUE" "$TRAIN_OUT/$method" \
      "${CFG_DIR}/train_experiment.json"
  fi
  echo "--- ${method}: already complete, skipping ---"
  prune_checkpoints "$method"
}

all_arms_complete() {
  local method
  # The one-process check covers only the default arms.
  [ "${STUDY_ARMS[*]}" = "sft dpo crsecpo" ] || return 1
  for method in sft dpo crsecpo; do
    [ -s "$TRAIN_OUT/$method/trainer_state.json" ] || return 1
  done
  python -m secpo.crsecpo.sweep_storage all-complete "$TRAIN_OUT"
}

train_arm() {
  local METHOD="$1" OUT="$TRAIN_OUT/$1" latest archive backup_archive worker_pid
  latest="$(python -m secpo.crsecpo.sweep_storage resume-source "$OUT")"
  if [ "$latest" = complete ]; then
    train_method "$METHOD" --prepare
    finish_completed_arm "$METHOD"
    return
  fi
  # Otherwise resume from the newest saved checkpoint if one exists.
  if [ -n "${latest}" ]; then
    echo "--- ${METHOD}: resuming from ${latest##*/} ---"
    train_method "${METHOD}" --resume-from-checkpoint "${latest}"
  else
    # Keep losses and judgments from interrupted runs that never saved a checkpoint.
    if [ -d "${OUT}" ]; then
      # Direct trainers and sweep drivers share this stable lock. Verify the
      # full training identity before moving previous losses or paid grades.
      (
        exec 9>>"${TRAIN_OUT}/.${METHOD}.training.lock"
        python -c 'import fcntl; fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)'
        train_method "${METHOD}" --prepare >/dev/null
        backup_archive=""
        if [ -n "${DRIVE_BACKUP:-}" ]; then backup_archive="$DRIVE_BACKUP/checkpoints/$METHOD"; fi
        archive="$(python -m secpo.crsecpo.sweep_storage archive-interrupted "$OUT" "$backup_archive")"
        echo "--- ${METHOD}: preserved previous progress at ${archive} ---"
      )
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
}

if all_arms_complete; then
  # Prepare in one process. Each verified arm can be graded and backed up even
  # if a later arm fails validation. pipefail propagates either failure.
  python -m secpo.crsecpo.training --prepare-completed-arms --config "$CFG_DIR/train_experiment.json" \
    --data-file "$FROZEN_DIR/train_pairs.jsonl" --output-dir "$TRAIN_OUT" |
    while IFS= read -r method; do
      case "$method" in sft|dpo|crsecpo) finish_completed_arm "$method" ;; *) exit 1 ;; esac
    done
else
  for method in "${STUDY_ARMS[@]}"; do
    if [[ "$method" == g[13] ]]; then python "${SCRIPT_DIR}/_make_reference_config.py" "$method"; fi
  done
  for method in "${STUDY_ARMS[@]}"; do train_arm "$method"; done
fi

if [ -n "$GRADE_PID" ]; then
  echo "Waiting for remaining validation grades."
  touch "$CRSECPO_VALIDATION_GRADE_QUEUE/finish"
  wait "$GRADE_PID"
  GRADE_PID=""
fi

echo "Trained adapters under ${TRAIN_OUT}: ${STUDY_ARMS[*]}."
