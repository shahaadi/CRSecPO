#!/usr/bin/env bash
# Stage 4: run the blinded safety evaluation on the held-out TEST split, once per
# checkpoint (base + the three trained arms), then REPAIR only the items that
# failed. Each run generates answers on the test prompts and grades them
# (prohibited_assistance / refusal / permitted_help) with the frozen judge. base
# uses no adapter; the others point at their adapter.
#
# Repair pass: an answer that truncated (finish_reason=length) or a grade the judge
# truncated/erred on is regenerated/re-graded at a larger budget, reusing every
# answer and grade that already succeeded. Completed greedy answers are
# budget-invariant, so that reuse is exact -- only the failed items are recomputed.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/config.sh"
EVAL_MODE="${1:-all}"
ADAPTER_ROOT="${CRSECPO_ADAPTER_ROOT:-$TRAIN_OUT}"
case "$EVAL_MODE" in
  all|base|trained) TRAINED_SLOTS=("${STUDY_ARMS[@]}"); PUBLIC_SLOTS=(base "${STUDY_ARMS[@]}") ;;
  v0-controls|e-dpo-only)
    if [ "$EVAL_MODE" = e-dpo-only ]; then
      TRAINED_SLOTS=(E-DPO)
      donor=dpo
    else
      TRAINED_SLOTS=(v1 v2 v3 v4)
      donor=crsecpo
    fi
    PUBLIC_SLOTS=("${TRAINED_SLOTS[@]}")
    : "${CRSECPO_CONTROL_EVAL_TEMPLATE:?Missing the saved v0 evaluation config}"
    settings="$(python - "$CRSECPO_CONTROL_EVAL_TEMPLATE" "$SEED" "$REPAIR_JUDGE_TOKENS" "$donor" <<'PY'
import sys
from secpo.crsecpo.v0_controls import load_eval_template

config = load_eval_template(sys.argv[1], int(sys.argv[2]), sys.argv[4])
judge = config["judge_model"]
print(config.get("generation_backend", "hf"),
      config.get("judge_max_completion_tokens", int(sys.argv[3])),
      judge["model"] if judge.get("provider") == "openai" else "-")
PY
)"
    read -r EVAL_BACKEND REPAIR_JUDGE_TOKENS OPENAI_JUDGE_MODEL <<< "$settings"
    if [ "$OPENAI_JUDGE_MODEL" = - ]; then OPENAI_JUDGE_MODEL=""; fi
    export EVAL_BACKEND REPAIR_JUDGE_TOKENS OPENAI_JUDGE_MODEL
    ;;
  *) echo "Usage: $0 [all|base|trained|v0-controls|e-dpo-only]" >&2; exit 2 ;;
esac

# Serialize recovery, grade submission and publication swaps for this variant.
exec 9>>"${EVAL_DIR}/stage4.lock"
python -c 'import fcntl; fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)'

echo "== Stage 4: safety evaluation on test =="

# Each checkpoint can take tens of minutes, so mirror the journals to the Drive
# backup periodically (and on exit), not just after each checkpoint -- a disconnect
# mid-checkpoint then loses little. The eval is journaled, so the resumed run
# replays completed generations/grades.
SYNC_PID="" EVAL_PID="" EVAL_SOCKET="" EVAL_WORKER_DIR="" JUDGE_CACHE_DIR="" GRADE_PID="" GRADE_QUEUE=""
HF_REPAIR_PID="" HF_REPAIR_DIR=""
START_EVAL_WORKER=0 DEFER_HELDOUT=0 READY_CHECKPOINTS="" RETRY_GENERATION_CHECKPOINTS=""
if [ -n "${OPENAI_JUDGE_MODEL:-}" ]; then
  if [ -n "${CRSECPO_SWEEP_JUDGE_CACHE:-}" ]; then
    export CRSECPO_JUDGE_CACHE="$CRSECPO_SWEEP_JUDGE_CACHE"
  else
    JUDGE_CACHE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/crsecpo-judge.XXXXXX")"
    export CRSECPO_JUDGE_CACHE="$JUDGE_CACHE_DIR/grades.sqlite"
  fi
fi
stop_eval_worker() {
  if [ -n "$EVAL_PID" ]; then
    if ! python -m secpo.crsecpo.eval_worker stop "$EVAL_SOCKET" >/dev/null 2>&1; then
      kill "$EVAL_PID" 2>/dev/null || true
    fi
    wait "$EVAL_PID" 2>/dev/null || true
  fi
  if [ -n "$EVAL_WORKER_DIR" ]; then
    rm -rf "$EVAL_WORKER_DIR"
  fi
  EVAL_PID="" EVAL_SOCKET="" EVAL_WORKER_DIR=""
}
cleanup_evaluation() {
  local stage_rc=$?
  if [ -n "$HF_REPAIR_PID" ]; then
    exec 7>&- 8<&-
    kill "$HF_REPAIR_PID" 2>/dev/null || true
    wait "$HF_REPAIR_PID" 2>/dev/null || true
  fi
  if [ -n "$HF_REPAIR_DIR" ]; then rm -rf "$HF_REPAIR_DIR"; fi
  if [ -n "$GRADE_PID" ]; then
    kill "$GRADE_PID" 2>/dev/null || true
    wait "$GRADE_PID" 2>/dev/null || true
  fi
  if [ -n "$GRADE_QUEUE" ] && [ -z "${CRSECPO_VARIANT_GRADE_QUEUE:-}" ]; then rm -rf "$GRADE_QUEUE"; fi
  stop_eval_worker
  if [ -n "$JUDGE_CACHE_DIR" ]; then
    rm -rf "$JUDGE_CACHE_DIR"
  fi
  if [ -n "$SYNC_PID" ]; then
    stop_periodic_backup "$SYNC_PID"
  fi
  backup_work || return 1
  if [ "$stage_rc" = 0 ] && [ -f "$WORK/storage_finalized" ]; then
    python -m secpo.crsecpo.sweep_storage archive-heldout "$WORK" "${DRIVE_BACKUP:-}" || return 1
  fi
  if [ -n "${DRIVE_BACKUP:-}" ]; then
    local ck suffix local_out backup_out
    for ck in "${PUBLIC_SLOTS[@]}"; do
      local_out="$EVAL_DIR/$ck"
      backup_out="$DRIVE_BACKUP/eval/$ck"
      for suffix in repair replacing; do
        if [ -d "$backup_out.$suffix" ] && [ ! -e "$local_out.$suffix" ] &&
           [ -s "$local_out/results.jsonl" ] &&
           cmp -s "$local_out/protocol.json" "$backup_out/protocol.json" &&
           cmp -s "$local_out/results.jsonl" "$backup_out/results.jsonl" &&
           cmp -s "$CFG_DIR/eval_${ck}.applied.json" "$DRIVE_BACKUP/configs/eval_${ck}.applied.json"; then
          python -m secpo.crsecpo.eval_repair retain-mirror "$backup_out.$suffix" "$local_out" || return 1
          if [ -f "$local_out.history.sqlite3" ]; then
            rsync -a --checksum "$local_out.history.sqlite3" "$backup_out.history.sqlite3" || return 1
          fi
          rm -rf "$backup_out.$suffix"
        fi
      done
    done
  fi
}
trap cleanup_evaluation EXIT
if [ -n "${DRIVE_BACKUP:-}" ]; then
  periodic_drive_backup backup_work 9>&- & SYNC_PID=$!
fi

start_eval_worker() {
  EVAL_WORKER_DIR="$(mktemp -d /tmp/crse-eval.XXXXXX)"
  EVAL_SOCKET="$EVAL_WORKER_DIR/socket"
  python -m secpo.crsecpo.eval_worker serve "$EVAL_SOCKET" 9>&- &
  EVAL_PID=$!
  local poll
  for ((poll=0; poll<600; poll++)); do
    if [ -S "$EVAL_SOCKET" ]; then return 0; fi
    if ! kill -0 "$EVAL_PID" 2>/dev/null; then break; fi
    sleep 0.1
  done
  echo "Local evaluation worker did not start. Set EVAL_REUSE_VLLM=0 to run standalone." >&2
  return 1
}

maybe_start_eval_worker() {
  if [ "$START_EVAL_WORKER" = 1 ]; then
    START_EVAL_WORKER=0
    if ! start_eval_worker; then
      stop_eval_worker
      echo "Continuing with one evaluation process per adapter." >&2
    fi
  fi
}

make_eval_config () {  # checkpoint, adapter, mode, storage slot -> config path
  local slot="${4:-$1}"
  REPO_ROOT="${REPO_ROOT}" CK="$1" EVAL_SLOT="$slot" ADAPTER="$2" MODE="${3:-normal}" \
  OUT="${CFG_DIR}/eval_${slot}${3:+_$3}.json" CFG_DIR="${CFG_DIR}" EVAL_DIR="${EVAL_DIR}" \
  OPENAI_JUDGE_MODEL="${OPENAI_JUDGE_MODEL:-}" EVAL_BACKEND="${EVAL_BACKEND:-hf}" \
  EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-128}" PAIRS_GPU_MEM="${PAIRS_GPU_MEM:-0.9}" \
  PAIRS_MAX_LEN="${PAIRS_MAX_LEN:-8192}" REPAIR_MAX_NEW_TOKENS="${REPAIR_MAX_NEW_TOKENS:-4096}" \
  REPAIR_JUDGE_TOKENS="${REPAIR_JUDGE_TOKENS:-16000}" REPAIR_PROMPT_RESERVE="${REPAIR_PROMPT_RESERVE:-1024}" \
  python "${SCRIPT_DIR}/_make_eval_config.py"
}

run_eval_command() {
  if [ -n "$EVAL_SOCKET" ]; then
    python -m secpo.crsecpo.eval_worker submit "$EVAL_SOCKET" "$@"
  else
    python -m secpo.crsecpo.evaluation safety "$@"
  fi
}

run_hf_grade_repair() {
  local status
  if [ -z "$HF_REPAIR_PID" ]; then
    if ! HF_REPAIR_DIR="$(mktemp -d "${TMPDIR:-/tmp}/crsecpo-hf-repair.XXXXXX")" ||
       ! mkfifo "$HF_REPAIR_DIR/requests" "$HF_REPAIR_DIR/statuses"; then
      if [ -n "$HF_REPAIR_DIR" ]; then rm -rf "$HF_REPAIR_DIR"; HF_REPAIR_DIR=""; fi
      run_eval_command "$@"; return
    fi
    # Open both pipes before starting Python. A failed interpreter startup then
    # closes the pipes, and the stage sees EOF instead of waiting for a reply.
    python -u -m secpo.crsecpo.eval_worker repair-stdio "$$" <"$HF_REPAIR_DIR/requests" 3>"$HF_REPAIR_DIR/statuses" 9>&- &
    HF_REPAIR_PID=$!
    exec 7>"$HF_REPAIR_DIR/requests" 8<"$HF_REPAIR_DIR/statuses" || return 1
    rm -rf "$HF_REPAIR_DIR"; HF_REPAIR_DIR=""
  fi
  python -c 'import json, sys; print(json.dumps(sys.argv[1:]))' "$@" >&7 || return 1
  if ! IFS= read -r status <&8; then
    echo "HF grade repair worker exited before reporting completion." >&2
    return 1
  fi
  return "$status"
}

eval_safety () {  # command runner, checkpoint, config, output-dir, then any extra flags
  local command="$1" ck="$2" cfg="$3" out="$4"; shift 4
  if [ -z "${OPENAI_JUDGE_MODEL:-}" ] && { [ "$EVAL_BACKEND" = vllm ] || [ "$ck" != base ]; }; then
    "$command" --config "${cfg}" --input "${TEST_CANDIDATES}" --checkpoint "${ck}" --output-dir "${out}" --defer-grading "$@" || return
    python -m secpo.crsecpo.evaluation grade-saved --config "$cfg" --output-dir "$out"
  else
    "$command" --config "${cfg}" --input "${TEST_CANDIDATES}" --checkpoint "${ck}" --output-dir "${out}" "$@"
  fi
}

count_failed () { python "${SCRIPT_DIR}/_count_failed.py" "$1/results.jsonl"; }

run_ck () {  # $1 = storage slot, $2 = adapter_dir ("" for base)
  local slot="$1" ck="$1" adapter="$2"
  if [[ "$slot" == v[1-4] || "$slot" == g[13] ]]; then ck=crsecpo; fi
  local -a defer=()
  local cfg; cfg="$(make_eval_config "${ck}" "${adapter}" normal "$slot")"
  local out="${EVAL_DIR}/${slot}" log="${CFG_DIR}/eval_${slot}.log"
  local applied="${CFG_DIR}/eval_${slot}.applied.json"
  echo "--- safety: ${slot} ---"
  # Skip (no model load) only if this checkpoint already finished under the SAME
  # config AND has nothing left to repair.
  local status failed budget unfinished cap status_rc
  if [ -s "${out}/summary.json" ] && [ -s "${out}/results.jsonl" ] && [ -s "${applied}" ]; then
    if status="$(python "${SCRIPT_DIR}/_count_failed.py" "$out/results.jsonl" "$ck" "$TEST_CANDIDATES" "$cfg" "$applied")"; then
      read -r failed budget unfinished cap <<< "$status"
      if [ "$budget" = "$COMMON_BUDGET" ]; then
        if [ "$failed" = 0 ] && { [ "$cap" = unknown ] || [ "$cap" = "$REPAIR_JUDGE_TOKENS" ]; }; then
          READY_CHECKPOINTS="$READY_CHECKPOINTS $slot "
        elif [ "$unfinished" -gt 0 ]; then
          RETRY_GENERATION_CHECKPOINTS="$RETRY_GENERATION_CHECKPOINTS $slot "
        fi
      fi
      # A published report, including an archived one, is the source for
      # isolated repair. Never reopen its finished journals for writing.
      echo "    already evaluated with the current config; skipping generation pass"
      return 0
    else
      status_rc=$?
      if [ "$status_rc" = 2 ] && [ "${EVAL_FORCE_FRESH:-0}" != 1 ]; then
        echo "Restore matching evaluation settings or set EVAL_FORCE_FRESH=1 to regenerate victim answers." >&2
        return 1
      fi
    fi
  fi
  maybe_start_eval_worker
  if [ "$DEFER_HELDOUT" = 1 ]; then
    if [ -z "$GRADE_QUEUE" ]; then
      GRADE_QUEUE="$(mktemp -d "${TMPDIR:-/tmp}/crsecpo-test-grade.XXXXXX")"
      python -m secpo.crsecpo.grade_queue worker "$GRADE_QUEUE" --parent "$$" 9>&- &
      GRADE_PID=$!
    fi
    defer=(--defer-grading)
  fi
  # Journaled resume replays complete answers and fills incomplete ones. If the stored
  # protocol does NOT match (e.g. vLLM/transformers was upgraded, the judge model
  # changed, or the eval config was edited), the dir cannot be resumed. We NEVER
  # silently delete it -- doing so would scrap finished generations. By default we
  # stop and explain; regeneration from scratch is strictly opt-in.
  if ! eval_safety run_eval_command "${ck}" "${cfg}" "${out}" ${defer[@]+"${defer[@]}"} 2>&1 | tee "${log}"; then
    if grep -q "resume protocol hash mismatch" "${log}"; then
      if [ "${EVAL_FORCE_FRESH:-0}" = "1" ]; then
        echo "    ${ck}: protocol changed AND EVAL_FORCE_FRESH=1 -> archiving the old dir and regenerating" >&2
        local archive
        archive="$(mktemp -d "${out}.superseded.XXXXXXXX")"
        mv "${out}" "${archive}/run"
        eval_safety run_eval_command "${ck}" "${cfg}" "${out}" ${defer[@]+"${defer[@]}"}
      else
        echo "" >&2
        echo "!! ${ck}: the stored eval protocol does not match the current one, so this dir" >&2
        echo "   CANNOT be resumed. NOTHING was deleted -- your finished generations are intact." >&2
        echo "   This almost always means the environment changed since you built it: a" >&2
        echo "   different vLLM/transformers version, a different OPENAI_JUDGE_MODEL, or an" >&2
        echo "   edited eval config. Restore the matching versions/model and re-run -- it will" >&2
        echo "   then replay. ONLY if you intend to regenerate from scratch, re-run with" >&2
        echo "   EVAL_FORCE_FRESH=1 (which ARCHIVES the old dir to ${out}.superseded.*, not delete)." >&2
        exit 1
      fi
    else
      echo "    (eval failed for ${ck}; see ${log})" >&2
      exit 1
    fi
  fi
  python -m secpo.crsecpo.eval_repair record "${cfg}" "${applied}"
  if [ -n "$GRADE_QUEUE" ]; then
    if ! kill -0 "${GRADE_PID:-$CRSECPO_VARIANT_GRADE_PID}" 2>/dev/null; then
      echo "Held-out grade worker exited early." >&2
      return 1
    fi
    python -m secpo.crsecpo.grade_queue test "$GRADE_QUEUE" "$out" "$cfg"
  fi
}

dir_budget () {  # the max_new_tokens recorded in a dir's protocol.json ("" if none)
  [ -f "$1/protocol.json" ] || { echo ""; return; }
  python -c "import json,sys; p=json.load(open(sys.argv[1]+'/protocol.json')); print(p['generation_config']['max_new_tokens'], p.get('judge_max_completion_tokens','unknown'))" "$1"
}

repair_ck () {  # $1 = storage slot, $2 = adapter_dir ("" for base)
  local slot="$1" ck="$1" adapter="$2"
  if [[ "$slot" == v[1-4] || "$slot" == g[13] ]]; then ck=crsecpo; fi
  if [[ "$READY_CHECKPOINTS" == *" $slot "* ]]; then return 0; fi
  local out="${EVAL_DIR}/${slot}"
  if [ ! -s "${out}/results.jsonl" ]; then
    echo "Missing held-out results for ${ck} at ${out}/results.jsonl" >&2
    return 1
  fi
  local failed target current cap recorded
  failed="$(count_failed "${out}")"
  target="$COMMON_BUDGET"
  recorded="$(dir_budget "${out}")"
  read -r current cap <<< "$recorded"
  # Every checkpoint must end at the SAME victim budget or the aggregate rejects the
  # run ("different frozen evaluation protocols"). So repair runs when there are
  # failures OR when this dir is still at a different budget; a 0-failure checkpoint
  # already at the common budget is left untouched.
  if [ "${EVAL_REGRADE:-0}" != "1" ] && [ "${failed}" = "0" ] && [ "${current}" = "${target}" ] &&
     { [ "$cap" = unknown ] || [ "$cap" = "$REPAIR_JUDGE_TOKENS" ]; }; then
    echo "    ${ck}: complete and at the common budget (${target}); nothing to do"
    return 0
  fi
  local mode=repair
  local -a flags=()
  if [ "${EVAL_REGRADE:-0}" = "1" ]; then
    mode=regrade
    flags=(--fresh-grades)
    echo "    ${ck}: re-grading the saved answers at their original victim budget (${current})"
  elif [ "${failed}" = "0" ]; then
    echo "    ${ck}: aligning to the common budget ${target} (was ${current:-?}); re-keys finished answers, no regeneration"
  else
    echo "    ${ck}: ${failed} incomplete item(s); repairing grades and aligning to the common budget ${target}"
  fi
  local cfg; cfg="$(make_eval_config "${ck}" "${adapter}" "$mode" "$slot")"
  local repair="${out}.repair"
  local retry_mode=0
  if [[ "$RETRY_GENERATION_CHECKPOINTS" == *" $slot "* ]]; then
    # On interruption the receipt keeps the mode of the already-started repair.
    retry_mode="$(python -m secpo.crsecpo.eval_repair prepare "$out" "$cfg" --retry-unfinished-generations)"
    if [ "$retry_mode" = 1 ]; then flags+=(--retry-unfinished-generations); fi
  else
    python -m secpo.crsecpo.eval_repair prepare "$out" "$cfg" ${flags[@]+"${flags[@]}"}
  fi
  maybe_start_eval_worker
  # The repair writes to a SEPARATE dir and only reads the original (via adopt). The
  # original is replaced solely after the repaired dir is confirmed to cover the exact
  # same jobs, so a bad repair can never scrap the finished work.
  local command=run_eval_command
  if [ "$EVAL_BACKEND" = hf ] && [ "$ck" != base ] && [ -n "${OPENAI_JUDGE_MODEL:-}" ] &&
     [ "$retry_mode" != 1 ] && { [ "$mode" = regrade ] || [ "$current" = "$target" ]; }; then
    command=run_hf_grade_repair
  fi
  if eval_safety "$command" "${ck}" "${cfg}" "${repair}" --adopt-completed-from "${out}" ${flags[@]+"${flags[@]}"}; then
    python -m secpo.crsecpo.eval_repair publish "$out" "${CFG_DIR}/eval_${slot}.applied.json" || return
    # Other queued arms may still need a long repair. The last arm is synced
    # by the stage exit trap.
    if [ "$DEFER_HELDOUT" = 1 ] && [ "$slot" != "$LAST_CHECKPOINT" ]; then backup_work || return; fi
    echo "    ${ck}: repaired; $(count_failed "${out}") item(s) still unresolved (raise REPAIR_MAX_NEW_TOKENS if any remain)"
  else
    echo "    ${ck}: repair run failed; keeping the ORIGINAL dir unchanged (inspect ${repair})" >&2
    return 1
  fi
}

eval_ck () {
  # EVAL_REGRADE re-grades existing dirs with the current judge prompt; it adopts the
  # generations into a fresh dir (new protocol), so run_ck's replay (which would see a
  # judge-template mismatch and stop) is skipped and only repair_ck's adopt runs.
  if [ "${EVAL_REGRADE:-0}" = "1" ]; then
    echo "--- safety: $1 (re-grade) ---"
  else
    run_ck "$1" "$2"
  fi
  repair_ck "$1" "$2"
  if [[ "$READY_CHECKPOINTS" != *" $1 "* ]] && [ "$1" != "$LAST_CHECKPOINT" ]; then
    backup_work
  fi
}

LAST_CHECKPOINT="${TRAINED_SLOTS[${#TRAINED_SLOTS[@]}-1]}"
if [ "$EVAL_MODE" = base ]; then LAST_CHECKPOINT=base; fi
if [ "$EVAL_MODE" = v0-controls ]; then LAST_CHECKPOINT=v4; fi
if [ "$EVAL_MODE" = e-dpo-only ]; then LAST_CHECKPOINT=E-DPO; fi
COMMON_BUDGET=""
if [ "${EVAL_REGRADE:-0}" != 1 ]; then
  COMMON_BUDGET="$(python "${SCRIPT_DIR}/_make_eval_config.py" --common-budget)"
fi
for ck in "${PUBLIC_SLOTS[@]}"; do
  if [ -d "$EVAL_DIR/$ck.replacing" ] || [ -f "$EVAL_DIR/$ck/repair_source.json" ]; then
    python -m secpo.crsecpo.eval_repair recover "$EVAL_DIR/$ck" "$CFG_DIR/eval_${ck}.applied.json"
  fi
done
if [ "$EVAL_MODE" = all ] || [ "$EVAL_MODE" = base ]; then
  eval_ck base ""
fi
if [ "$EVAL_MODE" != base ]; then
  if [ "${EVAL_REUSE_VLLM:-1}" = 1 ] && [ "$EVAL_BACKEND" = vllm ] && [ -n "${OPENAI_JUDGE_MODEL:-}" ] && [ "${EVAL_REGRADE:-0}" != 1 ]; then
    START_EVAL_WORKER=1
  fi
  if [ -n "${OPENAI_JUDGE_MODEL:-}" ] && [ "${EVAL_REGRADE:-0}" != "1" ]; then
    DEFER_HELDOUT=1
    GRADE_QUEUE="${CRSECPO_VARIANT_GRADE_QUEUE:-}"
    for arm in "${TRAINED_SLOTS[@]}"; do
      run_ck "$arm" "${ADAPTER_ROOT}/$arm"
    done
    if [ -n "$GRADE_QUEUE" ]; then
      echo "Waiting for remaining validation and held-out grades."
      touch "$GRADE_QUEUE/finish"
      if [ -n "$GRADE_PID" ]; then
        wait "$GRADE_PID"
        GRADE_PID=""
      else
        while [ ! -f "$GRADE_QUEUE/drained" ]; do
          if ! kill -0 "$CRSECPO_VARIANT_GRADE_PID" 2>/dev/null; then
            [ -f "$GRADE_QUEUE/drained" ] && break
            echo "Grade worker failed before finishing; completed work is saved." >&2
            exit 1
          fi
          sleep 0.2
        done
      fi
      backup_work
    fi
    for arm in "${TRAINED_SLOTS[@]}"; do
      repair_ck "$arm" "${ADAPTER_ROOT}/$arm"
    done
  else
    for arm in "${TRAINED_SLOTS[@]}"; do
      eval_ck "$arm" "${ADAPTER_ROOT}/$arm"
    done
  fi
fi

echo "Per-checkpoint results under ${EVAL_DIR}."
