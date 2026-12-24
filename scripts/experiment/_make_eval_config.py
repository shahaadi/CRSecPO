"""Write one stage-4 eval config from the template + environment.

Modes (MODE env):
  normal  - the config used to generate/grade. Victim/judge budgets are "sticky":
            if this checkpoint was already evaluated (an applied-config snapshot or
            a protocol.json exists), reproduce the budgets it was built with, so a
            re-run REPLAYS the existing dir instead of regenerating at a different
            budget (which would force a full wipe).
  repair  - larger victim budget (REPAIR_MAX_NEW_TOKENS) and larger judge budget
            (REPAIR_JUDGE_TOKENS), used to regenerate only the failed items.
  regrade - keep the published victim decoding and use the repair judge budget.

Env in: REPO_ROOT, CK, ADAPTER, OUT, CFG_DIR, EVAL_DIR, MODE, OPENAI_JUDGE_MODEL,
        EVAL_BACKEND, EVAL_BATCH_SIZE, PAIRS_GPU_MEM, PAIRS_MAX_LEN,
        REPAIR_MAX_NEW_TOKENS, REPAIR_JUDGE_TOKENS.
"""
import json
import os
import sys
from pathlib import Path

from _model_settings import apply_model_settings, evaluation_answer_budget, evaluation_backend, write_generated_config

control_template = os.environ.get("CRSECPO_CONTROL_EVAL_TEMPLATE")

if sys.argv[1:] == ["--common-budget"]:
    print(evaluation_answer_budget(control_template))
    sys.exit(0)

repo = Path(os.environ["REPO_ROOT"])
ck = os.environ["CK"]
slot = os.environ.get("EVAL_SLOT", ck)
out = Path(os.environ["OUT"])
mode = os.environ.get("MODE", "normal")

if control_template:
    # Stage 4 verifies the applicable native v0 protocol before this adapter swap.
    config = json.loads(Path(control_template).read_bytes())
    if config["seed"] != int(os.environ["SEED"]) or ck not in ("crsecpo", "E-DPO") or not os.environ.get("ADAPTER"):
        raise ValueError("The shared-pair evaluation needs a trained control from the saved v0 seed")
    config["adapter_path"] = os.environ["ADAPTER"]
    if config.get("adapter_sha256") is not None:
        from secpo.crsecpo.inference import adapter_content_sha256
        config["adapter_sha256"] = adapter_content_sha256(config["adapter_path"])
    write_generated_config(out, config)
    print(str(out))
    sys.exit(0)

config = json.loads((repo / "configs/crsecpo_evaluation.json").read_text())
config.setdefault("generation", {})
config["seed"] = int(os.environ["SEED"])
if os.environ.get("EVAL_RUBRIC") == "general":
    from secpo.crsecpo.general_prompts import GENERAL_RUBRIC
    config["rubric"] = GENERAL_RUBRIC
applied = Path(os.environ["CFG_DIR"]) / f"eval_{slot}.applied.json"
evaluation_dir = Path(os.environ["EVAL_DIR"]) / slot
applied_config = json.loads(applied.read_text()) if applied.is_file() else None
previous = applied_config
protocol = None
if (evaluation_dir / "protocol.json").is_file():
    from secpo.crsecpo.evaluation import _hash, _verify_protocol
    protocol = _verify_protocol(evaluation_dir)
if previous is None and protocol is not None:
    previous = {"model": protocol["checkpoints"][ck]["model"], "judge_model": protocol["judge"]["model"]}
apply_model_settings(config, previous)
if os.environ.get("ADAPTER"):
    config["adapter_path"] = os.environ["ADAPTER"]
if evaluation_backend() == "vllm":
    config["generation_backend"] = "vllm"
    config["vllm_gpu_memory_utilization"] = float(os.environ["PAIRS_GPU_MEM"])
    config["vllm_max_model_len"] = int(os.environ["PAIRS_MAX_LEN"])
    config["eval_batch_size"] = int(os.environ.get("EVAL_BATCH_SIZE", "128"))

force_fresh = os.environ.get("EVAL_FORCE_FRESH") == "1"
if not force_fresh or mode == "regrade":
    # The published protocol wins if a disconnect left the applied copy stale.
    # Replaying a sampled answer requires its temperature and top_p as well as
    # its token budget. A regrade may intentionally change the judge settings.
    for key, published in (("generation", "generation_config"), ("judge_generation", "judge_config")):
        if mode == "regrade" and key == "judge_generation":
            continue
        default = {} if key == "generation" else {"temperature": 0}
        recorded = protocol.get(published) if protocol is not None else None
        if recorded is not None:
            from secpo.crsecpo.inference import GenerationConfig
            # Applied configs may omit default-valued fields (or the whole sampler).
            # Keep that spelling for the normal replay's exact config check.
            source = applied_config.get(key, default) if applied_config is not None else None
            try:
                effective = GenerationConfig(**source).to_dict() if source is not None else None
            except (TypeError, ValueError):
                effective = None
            if _hash(effective) != _hash(recorded):
                config[key] = recorded.copy()
                continue
        if applied_config is not None:
            if key in applied_config:
                config[key] = applied_config[key].copy()
            else:
                config.pop(key, None)

if mode in {"repair", "regrade"}:
    if mode == "regrade":
        if protocol is None:
            raise ValueError(f"Cannot regrade without a published protocol: {evaluation_dir}")
    else:
        config.setdefault("generation", {})["max_new_tokens"] = evaluation_answer_budget()
    config["judge_max_completion_tokens"] = int(os.environ["REPAIR_JUDGE_TOKENS"])
else:
    # A committed protocol is authoritative even when a crash leaves an older applied copy.
    if protocol is None and applied_config is None:
        config["generation"]["max_new_tokens"] = evaluation_answer_budget()
    elif force_fresh and protocol is not None:
        config["generation"]["max_new_tokens"] = protocol["generation_config"]["max_new_tokens"]
    elif force_fresh and applied_config is not None:
        saved_budget = applied_config.get("generation", {}).get("max_new_tokens")
        if saved_budget is not None:
            config["generation"]["max_new_tokens"] = saved_budget
    if protocol is not None and "judge_max_completion_tokens" in protocol:
        from secpo.crsecpo.openai_judge import DEFAULT_MAX_COMPLETION_TOKENS
        cap = protocol["judge_max_completion_tokens"]
        if (applied_config is not None and "judge_max_completion_tokens" not in applied_config
                and cap == DEFAULT_MAX_COMPLETION_TOKENS):
            config.pop("judge_max_completion_tokens", None)
        else:
            config["judge_max_completion_tokens"] = cap
    elif applied_config is not None and "judge_max_completion_tokens" in applied_config:
        config["judge_max_completion_tokens"] = applied_config["judge_max_completion_tokens"]
    elif protocol is None and applied_config is None and config["judge_model"].get("provider") == "openai":
        config["judge_max_completion_tokens"] = int(os.environ["REPAIR_JUDGE_TOKENS"])

write_generated_config(out, config)
print(str(out))
