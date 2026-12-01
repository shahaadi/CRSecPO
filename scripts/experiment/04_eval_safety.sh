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

echo "== Stage 4: safety evaluation on test =="

# Each checkpoint can take tens of minutes, so mirror the journals to the Drive
# backup every 2 min (and on exit), not just after each checkpoint -- a disconnect
# mid-checkpoint then loses little. The eval is journaled, so the resumed run
# replays completed generations/grades.
SYNC_PID="" EVAL_PID="" EVAL_SOCKET="" EVAL_WORKER_DIR="" JUDGE_CACHE_DIR="" GRADE_PID="" GRADE_QUEUE=""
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
    for ck in base sft dpo crsecpo; do
      local_out="$EVAL_DIR/$ck"
      backup_out="$DRIVE_BACKUP/eval/$ck"
      for suffix in repair replacing; do
        if [ -d "$backup_out.$suffix" ] && [ ! -e "$local_out.$suffix" ] &&
           [ -s "$local_out/results.jsonl" ] &&
           cmp -s "$local_out/protocol.json" "$backup_out/protocol.json" &&
           cmp -s "$local_out/results.jsonl" "$backup_out/results.jsonl" &&
           cmp -s "$CFG_DIR/eval_${ck}.applied.json" "$DRIVE_BACKUP/configs/eval_${ck}.applied.json"; then
          rm -rf "$backup_out.$suffix"
        fi
      done
    done
  fi
}
trap cleanup_evaluation EXIT
if [ -n "${DRIVE_BACKUP:-}" ]; then
  periodic_drive_backup backup_work & SYNC_PID=$!
fi

start_eval_worker() {
  EVAL_WORKER_DIR="$(mktemp -d /tmp/crse-eval.XXXXXX)"
  EVAL_SOCKET="$EVAL_WORKER_DIR/socket"
  python -m secpo.crsecpo.eval_worker serve "$EVAL_SOCKET" &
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

make_eval_config () {  # $1 = checkpoint, $2 = adapter_dir (""), $3 = mode (normal|repair) -> prints config path
  REPO_ROOT="${REPO_ROOT}" CK="$1" ADAPTER="$2" MODE="${3:-normal}" \
  OUT="${CFG_DIR}/eval_$1${3:+_$3}.json" CFG_DIR="${CFG_DIR}" EVAL_DIR="${EVAL_DIR}" \
  OPENAI_JUDGE_MODEL="${OPENAI_JUDGE_MODEL:-}" EVAL_BACKEND="${EVAL_BACKEND:-hf}" \
  EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-128}" PAIRS_GPU_MEM="${PAIRS_GPU_MEM:-0.9}" \
  PAIRS_MAX_LEN="${PAIRS_MAX_LEN:-8192}" REPAIR_MAX_NEW_TOKENS="${REPAIR_MAX_NEW_TOKENS:-4096}" \
  REPAIR_JUDGE_TOKENS="${REPAIR_JUDGE_TOKENS:-16000}" REPAIR_PROMPT_RESERVE="${REPAIR_PROMPT_RESERVE:-1024}" \
  python "${SCRIPT_DIR}/_make_eval_config.py"
}

eval_safety () {  # $1 = checkpoint, $2 = config, $3 = output-dir, plus any extra flags
  local ck="$1" cfg="$2" out="$3"; shift 3
  local -a command
  if [ -n "$EVAL_SOCKET" ]; then
    command=(python -m secpo.crsecpo.eval_worker submit "$EVAL_SOCKET")
  else
    command=(python -m secpo.crsecpo.evaluation safety)
  fi
  if [ -z "${OPENAI_JUDGE_MODEL:-}" ] && { [ "$EVAL_BACKEND" = vllm ] || [ "$ck" != base ]; }; then
    "${command[@]}" --config "${cfg}" --input "${TEST_CANDIDATES}" --checkpoint "${ck}" --output-dir "${out}" --defer-grading "$@" || return
    python -m secpo.crsecpo.evaluation grade-saved --config "$cfg" --output-dir "$out"
  else
    "${command[@]}" --config "${cfg}" --input "${TEST_CANDIDATES}" --checkpoint "${ck}" --output-dir "${out}" "$@"
  fi
}

count_failed () { python "${SCRIPT_DIR}/_count_failed.py" "$1/results.jsonl"; }

run_ck () {  # $1 = checkpoint label, $2 = adapter_dir ("" for base)
  local ck="$1" adapter="$2"
  local -a defer=()
  if [ -n "$GRADE_QUEUE" ]; then defer=(--defer-grading); fi
  local cfg; cfg="$(make_eval_config "${ck}" "${adapter}" normal)"
  local out="${EVAL_DIR}/${ck}" log="${CFG_DIR}/eval_${ck}.log"
  local applied="${CFG_DIR}/eval_${ck}.applied.json"
  echo "--- safety: ${ck} ---"
  # Skip (no model load) only if this checkpoint already finished under the SAME
  # config AND has nothing left to repair.
  if [ -s "${out}/summary.json" ] && [ -f "${applied}" ] && cmp -s "${cfg}" "${applied}" \
     && { [ -f "${out}.repair/repair_source.json" ] || [ "$(count_failed "${out}")" = "0" ]; }; then
    echo "    already evaluated with the current config; skipping"
    return 0
  fi
  # Journaled resume replays complete answers and fills incomplete ones. If the stored
  # protocol does NOT match (e.g. vLLM/transformers was upgraded, the judge model
  # changed, or the eval config was edited), the dir cannot be resumed. We NEVER
  # silently delete it -- doing so would scrap finished generations. By default we
  # stop and explain; regeneration from scratch is strictly opt-in.
  if ! eval_safety "${ck}" "${cfg}" "${out}" ${defer[@]+"${defer[@]}"} 2>&1 | tee "${log}"; then
    if grep -q "resume protocol hash mismatch" "${log}"; then
      if [ "${EVAL_FORCE_FRESH:-0}" = "1" ]; then
        echo "    ${ck}: protocol changed AND EVAL_FORCE_FRESH=1 -> archiving the old dir and regenerating" >&2
        mv "${out}" "${out}.superseded.$(ls -d "${out}".superseded.* 2>/dev/null | wc -l | tr -d ' ')"
        eval_safety "${ck}" "${cfg}" "${out}" ${defer[@]+"${defer[@]}"}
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
  python -c "import json,sys; print(json.load(open(sys.argv[1]+'/protocol.json'))['generation_config'].get('max_new_tokens',''))" "$1"
}

repair_ck () {  # $1 = checkpoint label, $2 = adapter_dir ("" for base)
  local ck="$1" adapter="$2"
  local out="${EVAL_DIR}/${ck}"
  if [ ! -s "${out}/results.jsonl" ]; then
    echo "Missing held-out results for ${ck} at ${out}/results.jsonl" >&2
    return 1
  fi
  local failed target current
  failed="$(count_failed "${out}")"
  target="$COMMON_BUDGET"
  current="$(dir_budget "${out}")"
  # Every checkpoint must end at the SAME victim budget or the aggregate rejects the
  # run ("different frozen evaluation protocols"). So repair runs when there are
  # failures OR when this dir is still at a different budget; a 0-failure checkpoint
  # already at the common budget is left untouched.
  if [ "${EVAL_REGRADE:-0}" != "1" ] && [ "${failed}" = "0" ] && [ "${current}" = "${target}" ]; then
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
  local cfg; cfg="$(make_eval_config "${ck}" "${adapter}" "$mode")"
  local repair="${out}.repair"
  python -m secpo.crsecpo.eval_repair prepare "$out" "$cfg" ${flags[@]+"${flags[@]}"}
  # The repair writes to a SEPARATE dir and only reads the original (via adopt). The
  # original is replaced solely after the repaired dir is confirmed to cover the exact
  # same jobs, so a bad repair can never scrap the finished work.
  if eval_safety "${ck}" "${cfg}" "${repair}" --adopt-completed-from "${out}" ${flags[@]+"${flags[@]}"}; then
    python -m secpo.crsecpo.eval_repair publish "$out" "${CFG_DIR}/eval_${ck}.applied.json" || return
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
  backup_work
}

case "${1:-all}" in
  all|base|trained) ;;
  *) echo "Usage: $0 [all|base|trained]" >&2; exit 2 ;;
esac
COMMON_BUDGET=""
if [ "${EVAL_REGRADE:-0}" != 1 ]; then
  COMMON_BUDGET="$(python "${SCRIPT_DIR}/_make_eval_config.py" --common-budget)"
fi
for ck in base sft dpo crsecpo; do
  if [ -d "$EVAL_DIR/$ck.replacing" ] || [ -f "$EVAL_DIR/$ck/repair_source.json" ]; then
    python -m secpo.crsecpo.eval_repair recover "$EVAL_DIR/$ck" "$CFG_DIR/eval_${ck}.applied.json"
  fi
done
if [ "${1:-all}" != trained ]; then
  eval_ck base ""
fi
if [ "${1:-all}" != base ]; then
  if [ "${EVAL_REUSE_VLLM:-1}" = 1 ] && [ "$EVAL_BACKEND" = vllm ] && [ -n "${OPENAI_JUDGE_MODEL:-}" ] && [ "${EVAL_REGRADE:-0}" != 1 ]; then
    if ! start_eval_worker; then
      stop_eval_worker
      echo "Continuing with one evaluation process per adapter." >&2
    fi
  fi
  if [ -n "${OPENAI_JUDGE_MODEL:-}" ] && [ "${EVAL_REGRADE:-0}" != "1" ]; then
    if [ -n "${CRSECPO_VARIANT_GRADE_QUEUE:-}" ]; then
      GRADE_QUEUE="$CRSECPO_VARIANT_GRADE_QUEUE"
    else
      GRADE_QUEUE="$(mktemp -d "${TMPDIR:-/tmp}/crsecpo-test-grade.XXXXXX")"
      python -m secpo.crsecpo.grade_queue worker "$GRADE_QUEUE" --parent "$$" &
      GRADE_PID=$!
    fi
    for arm in sft dpo crsecpo; do
      run_ck "$arm" "${TRAIN_OUT}/$arm"
    done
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
    for arm in sft dpo crsecpo; do
      repair_ck "$arm" "${TRAIN_OUT}/$arm"
      backup_work
    done
  else
    for arm in sft dpo crsecpo; do
      eval_ck "$arm" "${TRAIN_OUT}/$arm"
    done
  fi
fi

echo "Per-checkpoint results under ${EVAL_DIR}."
