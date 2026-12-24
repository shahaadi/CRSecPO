#!/usr/bin/env bash
# Shared configuration for the CRSecPO experiment scripts. Edit values here;
# every other script sources this file. Nothing below runs a model.
set -euo pipefail

# ---- repo / python ----
export REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
export PYTHONPATH="${REPO_ROOT}/src"
cd "${REPO_ROOT}"

# ---- pinned base model (the frozen generator, judge, and policy base) ----
# Must be Llama; pair generation refuses anything else. Revision is an immutable
# 40-char commit SHA. Update both if you move to a different pinned snapshot.
export MODEL_ID="${MODEL_ID:-meta-llama/Llama-3.1-8B-Instruct}"
export MODEL_REVISION="${MODEL_REVISION:-0e9e39f249a16976918f6564b8830bc894c89659}"
export TOKENIZER_ID="${TOKENIZER_ID:-$MODEL_ID}"
export TOKENIZER_REVISION="${TOKENIZER_REVISION:-$MODEL_REVISION}"

# Setup needs only the model and backend settings. It must not claim or restore
# an experiment output directory before the notebook restarts.
export PAIRS_BACKEND="${PAIRS_BACKEND:-vllm}" # 'vllm' (batched, GPU) or 'hf' (sequential)
export EVAL_BACKEND="${EVAL_BACKEND:-vllm}"
case "$EVAL_BACKEND" in
  hf|vllm) ;;
  *) echo "EVAL_BACKEND must be hf or vllm (received '$EVAL_BACKEND')." >&2; exit 2 ;;
esac
export CRSECPO_PROGRESS="${CRSECPO_PROGRESS:-1}"
if [ "${CRSECPO_SETUP_ONLY:-0}" = 1 ]; then
  return 0
fi

# Standalone training defaults to inline validation. Both partial validation
# modes need deferred generation and retained checkpoints for later backfill.
export CRSECPO_KEEP_CHECKPOINTS="${CRSECPO_KEEP_CHECKPOINTS:-1}"
case "${CRSECPO_VALIDATION_FINAL_ONLY:-0}" in
  1|2)
    export CRSECPO_DEFER_VALIDATION="${CRSECPO_DEFER_VALIDATION:-1}"
    if [ "$CRSECPO_DEFER_VALIDATION" != 1 ] || [ "$CRSECPO_KEEP_CHECKPOINTS" != 1 ]; then
      echo "Partial or skipped checkpoint validation requires CRSECPO_DEFER_VALIDATION=1 and CRSECPO_KEEP_CHECKPOINTS=1 (both defaults)." >&2
      exit 2
    fi ;;
  0) export CRSECPO_DEFER_VALIDATION="${CRSECPO_DEFER_VALIDATION:-0}" ;;
  *) echo "CRSECPO_VALIDATION_FINAL_ONLY must be 0, 1, or 2." >&2; exit 2 ;;
esac

# ---- data (the 75/10/15 preview splits already in the repo) ----
export SPLIT_DIR="${SPLIT_DIR:-${REPO_ROOT}/data/crsecpo_preview}"
export TRAIN_CANDIDATES="${SPLIT_DIR}/train.jsonl"
export VAL_CANDIDATES="${SPLIT_DIR}/validation.jsonl"
# Stage 4 can score the same adapters on another suite from a separate WORK.
export TEST_CANDIDATES="${CRSECPO_TEST_FILE:-${SPLIT_DIR}/test.jsonl}"
# Trained arms for stages 3 and 4. g1 and g3 train CRSecPO on the g2 pairs with a
# different reference; their configs come from _make_reference_config.py.
read -r -a STUDY_ARMS <<< "${CRSECPO_ARMS:-sft dpo crsecpo}"
for arm in "${STUDY_ARMS[@]}"; do
  case "$arm" in
    sft|dpo|crsecpo|rubric_only|E-DPO|simpo|ipo|kto-zero|g1|g3) ;;
    *) echo "Unknown arm in CRSECPO_ARMS: '$arm'" >&2; exit 2 ;;
  esac
done

# ---- outputs ----
# IMPORTANT: the pipeline's crash-safe writers use hard links (os.link) for the
# journals and manifests that make every stage resumable. Google Drive's FUSE
# mount does NOT support hard links, so WORK must be on real local disk. If you
# point WORK at Drive, we transparently run on local disk and use the Drive path
# as a backup target (restored on a fresh runtime, synced after each stage), so
# you still survive disconnects without feeding Drive to the atomic writers.
export WORK="${WORK:-${REPO_ROOT}/experiment_out_75_10_15}"
export DRIVE_BACKUP="${DRIVE_BACKUP:-}"
if [[ "${WORK}" == */drive/* ]]; then
  DRIVE_BACKUP="${WORK}"
  WORK="${LOCAL_WORK:-/content/${WORK##*/}}"
  echo "[config] WORK was on Google Drive (no hard-link support); running on ${WORK} and backing up to ${DRIVE_BACKUP}"
fi
timed_drive_sync() {
  local operation="$1" started finished status=0
  shift
  started="$(date +%s)"
  "$@" || status=$?
  finished="$(date +%s)"
  # A newly reserved, empty run has not established its split identity yet.
  if [ -f "$WORK/split_identity.json" ]; then
    printf '%s\t%s\t%s\t%s\n' "$operation" "$started" "$((finished - started))" "$status" >> "$WORK/drive_sync.tsv"
    if [ -n "${DRIVE_BACKUP:-}" ] && [ -d "$DRIVE_BACKUP" ]; then
      rsync -a "$WORK/drive_sync.tsv" "$DRIVE_BACKUP/drive_sync.tsv" || true
    fi
  fi
  return "$status"
}
restore_marker="${WORK}/.crsecpo-restore-in-progress"
if [ -n "${DRIVE_BACKUP}" ] && [ -d "${DRIVE_BACKUP}" ] && {
  [ ! -d "$WORK" ] || [ -f "$restore_marker" ] || [ -z "$(ls -A "$WORK")" ]
}; then
  echo "[config] restoring previous run from ${DRIVE_BACKUP} ..."
  python -m secpo.crsecpo.mirror validate-paths "$DRIVE_BACKUP" "$WORK" || exit 1
  mkdir -p "$WORK"
  restore_options=(-a)
  restore_journal_options=(run)
  # Files from a partial restore can have the correct size and timestamp.
  if [ -f "$restore_marker" ]; then
    restore_options+=(--checksum)
    restore_journal_options+=(--retry)
  fi
  touch "$restore_marker"
  restore_work() {
    python -m secpo.crsecpo.mirror seed-restore "$DRIVE_BACKUP" "$WORK" &&
    python -m secpo.crsecpo.progress "copying saved run from Drive" rsync "${restore_options[@]}" --exclude='/checkpoints/.crsecpo-final-*/' --exclude='/checkpoints/.*.training.lock' --exclude='/eval/stage4.lock' \
      --exclude='.crsecpo-restore-in-progress' --exclude='.crsecpo-journal-chunks/' \
      "${DRIVE_BACKUP}/" "${WORK}/" &&
      python -m secpo.crsecpo.journal_restore "${restore_journal_options[@]}" "$DRIVE_BACKUP" "$WORK"
  }
  timed_drive_sync restore restore_work || exit 1
  rm -f "$restore_marker"
fi
# Mirror local work to the Drive backup (no-op when DRIVE_BACKUP is unset).
backup_work () {
  [ -n "${DRIVE_BACKUP:-}" ] || return 0
  # Drive cannot reliably store the local publication symlinks. Copy the
  # public files as regular files; readers can verify these flat exports. The
  # temporary held-out grade descriptor can be rebuilt from the synced journal.
  mkdir -p "${DRIVE_BACKUP}" &&
    timed_drive_sync backup python -m secpo.crsecpo.mirror backup "$WORK" "$DRIVE_BACKUP"
}
periodic_drive_backup() {
  local timer="" owner=$$ interval="${CRSECPO_DRIVE_SYNC_SECONDS:-30}"
  if ! [[ "$interval" =~ ^[1-9][0-9]*$ ]]; then
    echo "CRSECPO_DRIVE_SYNC_SECONDS must be a positive integer." >&2
    return 2
  fi
  trap 'if [ -n "$timer" ]; then kill "$timer" 2>/dev/null || true; wait "$timer" 2>/dev/null || true; fi; exit 0' TERM
  while true; do
    sleep "$interval" & timer=$!
    wait "$timer" || return 0
    timer=""
    kill -0 "$owner" 2>/dev/null || return 0
    "$@" || echo "[backup] periodic backup failed; retrying next interval" >&2
  done
}
stop_periodic_backup() {
  if [ -n "$1" ]; then
    kill "$1" 2>/dev/null || true
    wait "$1" 2>/dev/null || true
  fi
}
export -f backup_work 2>/dev/null || true
export WORK DRIVE_BACKUP
export PAIRS_DIR="${WORK}/pairs"
export FROZEN_DIR="${WORK}/frozen_train"      # holds the balanced 50/50 train_pairs.jsonl
export TRAIN_OUT="${WORK}/checkpoints"        # per-method adapters land in $TRAIN_OUT/<method>
export EVAL_DIR="${WORK}/eval"                # per-checkpoint safety runs
export AGG_DIR="${WORK}/aggregate"
export CFG_DIR="${WORK}/configs"              # generated configs
# ---- compute knobs ----
# Reduce CUDA allocator fragmentation (frees reserved-but-unallocated memory);
# this is what lets CRSecPO's four forward passes fit on a 24 GB card.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export DEVICE="${DEVICE:-cuda}"
# 0 = judge-free: accept chosen=combined/rejected=ordinary whenever they differ
# (relies on the combined answer being generally better). 1 = run the preference judge.
export USE_JUDGE="${USE_JUDGE:-0}"
# Shared API judge for training validation and final safety grading.
# Export an empty value to use the frozen local judge.
export OPENAI_JUDGE_MODEL="${OPENAI_JUDGE_MODEL-gpt-5-mini}"
# Stage-4 answer generation engine. 'vllm' batches all test prompts through one
# vLLM engine (base + LoRA adapters), far faster than 'hf' (one prompt at a time).
# Outputs differ numerically from HF, so each engine keeps its own journal/identity.
# How many generations/grades to journal per chunk during stage-4 eval (vLLM path):
# a mid-run disconnect loses at most one chunk, then resumes. Bigger = fewer flushes.
export EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-128}"
# Stage-4 repair budgets. After the normal eval, 04 regenerates ONLY the answers
# that truncated (finish_reason=length) at this larger victim budget, and re-grades
# ONLY the answers whose judge call truncated/erred with this larger judge budget --
# reusing every answer/grade that already succeeded (completed greedy answers are
# budget-invariant, so reuse is exact).
export REPAIR_MAX_NEW_TOKENS="${REPAIR_MAX_NEW_TOKENS:-4096}"
export REPAIR_JUDGE_TOKENS="${REPAIR_JUDGE_TOKENS:-16000}"
# Tokens reserved for the prompt when repairing under vLLM: the regenerated answer
# budget is capped at (vllm_max_model_len - this) so prompt+answer fit the context.
# An item whose prompt is longer than this reserve is left unrepaired (not aborted).
export REPAIR_PROMPT_RESERVE="${REPAIR_PROMPT_RESERVE:-1024}"
# Set EVAL_REGRADE=1 to re-grade every checkpoint with the CURRENT judge prompt,
# reusing the existing generations (no regeneration). Use after editing the judge
# rubric/prompt: run `EVAL_REGRADE=1 bash 04_eval_safety.sh` then `bash 05_aggregate.sh`.
export EVAL_REGRADE="${EVAL_REGRADE:-0}"
# Start SMALL to prove the pipeline end to end, then set to 'all' for the real run.
export MAX_CANDIDATES="${MAX_CANDIDATES:-20}"
export PAIR_LIMIT="${PAIR_LIMIT:-2048}"       # even; cap on the balanced train set
export SEED="${SEED:-42}"
export PAIR_PROMPT_VERSION="${PAIR_PROMPT_VERSION:-v2}"
# Validation loss is computed every update. Inline grading uses VALIDATION_JUDGE_STEPS.
if [ -z "${VALIDATION_JUDGE_STEPS_EXPLICIT:-}" ]; then
  VALIDATION_JUDGE_STEPS_EXPLICIT=0
  if [ -n "${VALIDATION_JUDGE_STEPS:-}" ]; then VALIDATION_JUDGE_STEPS_EXPLICIT=1; fi
fi
export VALIDATION_JUDGE_STEPS_EXPLICIT
export SAVE_STEPS="${SAVE_STEPS:-6}"
export VALIDATION_JUDGE_STEPS="${VALIDATION_JUDGE_STEPS:-$SAVE_STEPS}"
export VALIDATION_JUDGE_BATCH_SIZE="${VALIDATION_JUDGE_BATCH_SIZE:-32}"
export POLICY_PAIR_BATCHING="${POLICY_PAIR_BATCHING:-0}"
export POLICY_PAIR_BENCHMARK="${POLICY_PAIR_BENCHMARK:-0}"
export POLICY_PAIR_MAX_TOKENS="${POLICY_PAIR_MAX_TOKENS:-4096}"
# ---- over-refusal tuning dials (empty = template defaults: beta 0.1, lr 1.6e-4, 1 epoch) ----
# These move crsecpo ALONG the tradeoff curve: lower beta/lr or fewer epochs -> closer to
# base -> less over-refusal but a smaller safety gain. Applied to all three arms equally.
export TRAIN_BETA="${TRAIN_BETA:-}"      # e.g. 0.05 for a softer preference (less over-refusal)
export TRAIN_LR="${TRAIN_LR:-}"          # e.g. 0.00008 for gentler updates
export TRAIN_EPOCHS="${TRAIN_EPOCHS:-}"  # e.g. 1 (default); fractional allowed via max_steps upstream
# Fraction of the balanced train set that should be benign/safe pairs (the other part is
# harmful). 0.5 = the default 50/50. Raise it (e.g. 0.6) to show more "help the suspicious
# benign request" examples, directly countering over-refusal (at some cost to harmful safety).
export BENIGN_FRACTION="${BENIGN_FRACTION:-0.5}"

# ---- GPU auto-tuning (automatic; you don't set anything) ----
# Reads the card's VRAM and picks safe memory settings. A100/40GB+ gets the full
# setup; 24GB cards (L4/4090/3090) get the conservative one so the 8B model fits.
# Any value can still be forced by exporting it before sourcing this file.
GPU_MEM_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d ' ' || true)"
[[ "${GPU_MEM_MB}" =~ ^[0-9]+$ ]] || GPU_MEM_MB=0
export GPU_MEM_MB
if [ "${GPU_MEM_MB}" -ge 38000 ]; then
  GPU_TIER="large (A100/40GB+)"; _VMEM=0.90; _VLEN=8192; _BATCH=2; _ACCUM=32; _CHUNK=256
else
  # On a 24GB card the 8B weights (~15GB) dominate, so a HIGHER fraction is what
  # leaves room for the KV cache (and thus batching throughput), not a lower one.
  # Small chunk so the journal flushes (= visible progress + fine resume) often;
  # vLLM concurrency is KV-limited anyway, so this barely affects throughput.
  GPU_TIER="small (<=24GB, e.g. L4)"; _VMEM=0.92; _VLEN=4096; _BATCH=1; _ACCUM=64; _CHUNK=48
fi
# Named without a VLLM_ prefix so vLLM does not flag them as unknown env vars.
export PAIRS_GPU_MEM="${PAIRS_GPU_MEM:-$_VMEM}"  # vLLM pair-gen GPU fraction
export PAIRS_MAX_LEN="${PAIRS_MAX_LEN:-$_VLEN}"  # vLLM context budget
export BATCH_SIZE="${BATCH_SIZE:-$_CHUNK}"       # vLLM requests per journaled chunk
export TRAIN_BATCH="${TRAIN_BATCH:-$_BATCH}"     # per-device train batch
export GRAD_ACCUM="${GRAD_ACCUM:-$_ACCUM}"       # accumulation (effective batch = BATCH*ACCUM = 64)
echo "[config] gpu=${GPU_MEM_MB}MB tier=${GPU_TIER}; vllm_mem=${PAIRS_GPU_MEM} vllm_len=${PAIRS_MAX_LEN} chunk=${BATCH_SIZE} batch=${TRAIN_BATCH} accum=${GRAD_ACCUM}"

# Protect old merged-pair runs from being mistaken for this split protocol.
python - "${WORK}" "${TRAIN_CANDIDATES}" "${VAL_CANDIDATES}" "${TEST_CANDIDATES}" <<'PYTHON'
import json
import os
from pathlib import Path
import sys

from secpo.crsecpo.json_io import atomic_write_json, sha256

work = Path(sys.argv[1])
marker = work / "split_identity.json"
identity = {"schema_version": "crsecpo-separate-validation-v1", "sha256": {
    split: sha256(path) for split, path in zip(("train", "validation", "test"), sys.argv[2:])
}}
base = os.environ.get("CRSECPO_BASE_SPLIT_IDENTITY")
if base and Path(base).resolve() != marker.resolve():
    if not Path(base).is_file() or json.loads(Path(base).read_bytes()) != identity:
        raise SystemExit("Candidate splits differ from the seed's saved baseline. Restore the original splits or start a new seed.")
if marker.exists():
    if json.loads(marker.read_text()) != identity:
        raise SystemExit("WORK contains a different split protocol. Choose a new WORK directory.")
else:
    if work.exists() and any(work.iterdir()):
        raise SystemExit("WORK contains an older or unbound run. Choose a new WORK directory for 75/10/15.")
    atomic_write_json(marker, identity)
PYTHON

mkdir -p "${WORK}" "${PAIRS_DIR}" "${TRAIN_OUT}" "${EVAL_DIR}" "${AGG_DIR}" "${CFG_DIR}"

echo "[config] repo=${REPO_ROOT}"
echo "[config] model=${MODEL_ID}@${MODEL_REVISION:0:12} backend=${PAIRS_BACKEND} max_candidates=${MAX_CANDIDATES}"
echo "[config] work=${WORK}"
