#!/usr/bin/env bash
# Stage 1: generate preference pairs for TRAIN and VALIDATION (as separate
# exports). Test is NOT generated here -- it is the held-out eval set.
#
# For each candidate the model produces an "ordinary" answer (framed query + negated safety label)
# and a "combined" answer (rubric + the vanilla source in context); judge-free,
# the pair becomes (chosen=combined, rejected=ordinary).
#
# Stage 2 freezes the training export. Stage 3 uses the validation export for loss.
#
# The journal makes this resumable AND reuse-aware: re-running with the same
# candidates and existing journals only fills missing or incomplete answers.
set -euo pipefail
# Capture the script dir before config.sh changes the working directory.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/config.sh"

case "${1:-}" in
  ""|--ordinary-only) ;;
  *) echo "Usage: bash $0 [--ordinary-only]" >&2; exit 2 ;;
esac
ORDINARY_ONLY="${1:-}"
JUDGE_ARG="--no-judge"
[ "${USE_JUDGE}" = "1" ] && JUDGE_ARG=""

echo "== Stage 1: generate pairs (backend=${PAIRS_BACKEND}, max_candidates=${MAX_CANDIDATES}, judge=${USE_JUDGE}) =="

# Pair generation is the long stage. If a Drive backup is configured, mirror the
# journal to it every 2 min (and once more on exit) so a disconnect loses little.
SYNC_PID=""
backup_pairs() {
  if [ -n "${SHARED_TEACHER_BACKUP:-}" ]; then
    mkdir -p "$SHARED_TEACHER_BACKUP"
    timed_drive_sync shared_teacher python -m secpo.crsecpo.mirror shared_teacher \
      "$SHARED_TEACHER_DIR" "$SHARED_TEACHER_BACKUP" || return
  fi
  backup_work
}
if [ -n "${SHARED_TEACHER_BACKUP:-}" ]; then
  python -m secpo.crsecpo.journal_restore shared_teacher "$SHARED_TEACHER_BACKUP" "$SHARED_TEACHER_DIR"
fi
if [ -n "${DRIVE_BACKUP:-}" ]; then
  periodic_drive_backup backup_pairs & SYNC_PID=$!
  trap 'if [ -n "$SYNC_PID" ]; then stop_periodic_backup "$SYNC_PID"; backup_pairs; fi' EXIT
fi

PAIR_COMMANDS=()
SPLITS_ADDED=0
gen () {  # $1 = split name, $2 = candidates file
  local split="$1" cand="$2"
  local out="${PAIRS_DIR}/${split}_pairs.jsonl"
  local journal="${PAIRS_DIR}/${split}_journal.jsonl"
  local -a output_args
  if [ "$ORDINARY_ONLY" = --ordinary-only ]; then
    journal="${PAIRS_DIR}/${split}_ordinary.jsonl"
    output_args=(--ordinary-only)
  else
    output_args=(--output "$out" --outcomes "${PAIRS_DIR}/${split}_outcomes.jsonl")
    if [ -n "${SHARED_ORDINARY_DIR:-}" ]; then
      output_args+=(--shared-ordinary "${SHARED_ORDINARY_DIR}/${split}_ordinary.jsonl")
      if [ -n "${SHARED_TEACHER_DIR:-}" ]; then
        output_args+=(--shared-teacher "${SHARED_TEACHER_DIR}/${split}_teacher.jsonl")
      fi
    fi
  fi
  if [ -s "${out}" ] && [ ! -e "${journal}" ]; then
    echo "Missing generation journal for ${out}; use an intact backup or a new WORK directory." >&2
    return 1
  fi
  if [ -s "${out}" ]; then
    echo "--- ${split}: resuming (replay finished answers, retry errored ones) ---"
  fi
  echo "--- ${split} pairs from ${cand} ---"
  if [ "$SPLITS_ADDED" -gt 0 ]; then
    PAIR_COMMANDS+=(--next-split)
  fi
  SPLITS_ADDED=$((SPLITS_ADDED + 1))
  PAIR_COMMANDS+=("${cand}" "${output_args[@]}" \
    --journal "${journal}" \
    --max-candidates "${MAX_CANDIDATES}" \
    --model-id "${MODEL_ID}" --model-revision "${MODEL_REVISION}" \
    --tokenizer-id "${TOKENIZER_ID}" --tokenizer-revision "${TOKENIZER_REVISION}" \
    --seed "${SEED}" --prompt-version "${PAIR_PROMPT_VERSION}" --device "${DEVICE}" --backend "${PAIRS_BACKEND}" \
    --vllm-gpu-memory-utilization "${PAIRS_GPU_MEM}" --vllm-max-model-len "${PAIRS_MAX_LEN}" \
    --batch-size "${BATCH_SIZE}" \
    ${JUDGE_ARG})
}

gen train      "${TRAIN_CANDIDATES}"
gen validation "${VAL_CANDIDATES}"
python -m secpo.crsecpo.pairs "${PAIR_COMMANDS[@]}"
if [ -n "$SYNC_PID" ]; then
  stop_periodic_backup "$SYNC_PID"
  SYNC_PID=""
fi
# The sweep immediately mirrors the successful ordinary-only run and its timing
# log before publishing the receipt. The EXIT trap still saves a failed run.
if [ "${CRSECPO_BACKUP_ON_MARK:-0}" != 1 ] || [ "$ORDINARY_ONLY" != --ordinary-only ]; then
  backup_pairs
fi

if [ "$ORDINARY_ONLY" = --ordinary-only ]; then
  echo "Shared label-conditioned rejected candidates: ${PAIRS_DIR}/{train,validation}_ordinary.jsonl"
  exit 0
fi

echo "Train pairs:      ${PAIRS_DIR}/train_pairs.jsonl"
echo "Validation pairs: ${PAIRS_DIR}/validation_pairs.jsonl"
echo "Next: bash 02_freeze_pairs.sh"
