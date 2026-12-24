"""Write the shared experiment training config from the released template.

One config drives all three arms (sft/dpo/crsecpo): the only thing that differs
between arms is --method, so their training configs stay identical and the runs
count as "comparable". Training runs one full epoch and keeps the end-of-epoch
checkpoint (no validation-based selection). save_strategy="steps" still writes
periodic checkpoints so a disconnect can resume; the final model saved after the
epoch is the one used.

Env in: REPO_ROOT, CFG_DIR, MODEL_ID, MODEL_REVISION, TRAIN_OUT, FROZEN_DIR,
        SAVE_STEPS.
"""
import json, os
from pathlib import Path
from types import SimpleNamespace

from secpo.crsecpo.inference import ModelSpec
from _model_settings import apply_model_settings, evaluation_answer_budget, write_generated_config

repo = Path(os.environ["REPO_ROOT"])
template = json.loads((repo / "configs/train_crsecpo_llama31.json").read_text())
judge_config = json.loads((repo / "configs/crsecpo_evaluation.json").read_text())
seed = int(os.environ["SEED"])
judge_config["seed"] = seed
if os.environ.get("EVAL_RUBRIC") == "general":
    from secpo.crsecpo.general_prompts import GENERAL_RUBRIC
    judge_config["rubric"] = GENERAL_RUBRIC

out = Path(os.environ["CFG_DIR"]) / "train_experiment.json"
saved = json.loads(out.read_text()) if out.is_file() else None
previous_judge = saved.get("validation_judge_config") if saved else None
apply_model_settings(judge_config, previous_judge, training_run=saved)
if previous_judge is None:
    judge_config["generation"]["max_new_tokens"] = evaluation_answer_budget()
    if judge_config["judge_model"].get("provider") == "openai":
        judge_config["judge_max_completion_tokens"] = int(os.environ.get("REPAIR_JUDGE_TOKENS", "16000"))
else:
    # Preserve the exact recorded sampler, rubric, precision and judge budget.
    # The model resolver above still detects an explicitly changed model pin.
    judge_config = {**previous_judge, "model": judge_config["model"], "judge_model": judge_config["judge_model"]}
policy = ModelSpec(os.environ["MODEL_ID"], os.environ["MODEL_REVISION"],
                   os.environ.get("TOKENIZER_ID", os.environ["MODEL_ID"]),
                   os.environ.get("TOKENIZER_REVISION", os.environ["MODEL_REVISION"]))


def flag(name, default=False):
    value = os.environ.get(name, "1" if default else "0")
    if value not in {"0", "1"}:
        raise ValueError(f"{name} must be 0 or 1")
    return value == "1"


gpu_memory_mb = int(os.environ.get("GPU_MEM_MB", "0"))
fresh_batch_size = 8 if gpu_memory_mb >= 38000 else 4
train_batch_size = int(os.environ["TRAIN_BATCH"])
fresh_eval_batch_size = train_batch_size * (4 if gpu_memory_mb >= 70000 else 2)
fast_eval_batch_size = os.environ.get("PREFERENCE_EVAL_BATCH_SIZE")
validation_generation_batch_size = int(os.environ.get(
    "VALIDATION_GENERATION_BATCH_SIZE", str(fresh_batch_size if saved is None else saved.get("validation_generation_batch_size", 1))))

template.update({
    "seed": seed,
    "data_seed": seed,
    "policy_pair_batching": flag("POLICY_PAIR_BATCHING"),
    "policy_pair_benchmark": flag("POLICY_PAIR_BENCHMARK"),
    "policy_pair_max_tokens": int(os.environ.get("POLICY_PAIR_MAX_TOKENS", "4096")),
    "model_name_or_path": os.environ["MODEL_ID"],
    "model_revision": os.environ["MODEL_REVISION"],
    **policy.tokenizer_overrides(),
    # Overridden on the CLI per stage, but must be present and valid here.
    "data_file": str(Path(os.environ["FROZEN_DIR"]) / "train_pairs.jsonl"),
    "eval_data_file": str(Path(os.environ["PAIRS_DIR"]) / "validation_pairs.jsonl"),
    "validation_candidates_file": os.environ["VAL_CANDIDATES"],
    "eval_strategy": "steps",
    # Periodic judged validation needs the loss at every step. Without it, a wider
    # interval saves most of the validation cost and leaves training unchanged.
    "eval_steps": int((saved or {}).get("eval_steps", os.environ.get("EVAL_STEPS", "1"))),
    "validation_judge_config": judge_config,
    "validation_judge_steps": int(saved["validation_judge_steps"] if (
        saved is not None and "validation_judge_steps" in saved
        and not flag("VALIDATION_JUDGE_STEPS_EXPLICIT", False)) else os.environ["VALIDATION_JUDGE_STEPS"]),
    "validation_judge_batch_size": int(os.environ["VALIDATION_JUDGE_BATCH_SIZE"]),
    "validation_generation_batch_size": validation_generation_batch_size,
    "validation_length_bucketing": validation_generation_batch_size > 1 and flag(
        "VALIDATION_LENGTH_BUCKETING", saved is None or saved.get("validation_length_bucketing", False)),
    "validation_adaptive_batching": validation_generation_batch_size > 1 and flag(
        "VALIDATION_ADAPTIVE_BATCHING", saved is None or saved.get("validation_adaptive_batching", False)),
    "preference_eval_batch_size": (
        int(fast_eval_batch_size) if fast_eval_batch_size is not None else
        fresh_eval_batch_size if saved is None else saved.get("preference_eval_batch_size")
    ),
    "eval_policy_pair_batching": flag(
        "EVAL_POLICY_PAIR_BATCHING", saved is None or saved.get("eval_policy_pair_batching", False)),
    "validation_verify_batching": validation_generation_batch_size > 1 and (
        saved is None or saved.get("validation_verify_batching", False)),
    "selective_policy_logits": flag("SELECTIVE_POLICY_LOGITS",
                                    saved is None or saved.get("selective_policy_logits", False)),
    "output_dir": os.environ["TRAIN_OUT"],
    # Auto-tuned for the detected GPU (set in config.sh). Effective batch is kept
    # constant (batch * accum = 64), so the optimization is unchanged across cards.
    "per_device_train_batch_size": train_batch_size,
    "gradient_accumulation_steps": int(os.environ["GRAD_ACCUM"]),
    # The checkpoint interval is part of the recorded training identity on resume.
    "save_strategy": "steps",
    "save_steps": int((saved or {}).get("save_steps", os.environ["SAVE_STEPS"])),
})

# Tunable training strength (set in config.sh; defaults keep the template values).
# Lower TRAIN_BETA / TRAIN_LR or fewer TRAIN_EPOCHS pull crsecpo back toward base
# behaviour -- less over-refusal, but a smaller safety gain. These apply to all three
# arms identically, so the runs stay comparable.
strength_source = saved or {}
v0_config = os.environ.get("CRSECPO_V0_TRAIN_CONFIG")
if saved is None and v0_config and Path(v0_config).is_file():
    # A cold resume can start a new variant after v0 was evicted locally.
    strength_source = json.loads(Path(v0_config).read_bytes())
    if strength_source["seed"] != seed or ModelSpec.from_training_config(SimpleNamespace(**strength_source)) != policy:
        raise ValueError("Saved v0 training settings belong to a different seed, model or tokenizer")
for env_key, config_key, cast in (("TRAIN_BETA", "beta", float),
                                  ("TRAIN_LR", "learning_rate", float),
                                  ("TRAIN_EPOCHS", "num_train_epochs", float)):
    if os.environ.get(env_key):
        template[config_key] = cast(os.environ[env_key])
    elif config_key in strength_source:
        template[config_key] = strength_source[config_key]

# Preserve the existing choice when resuming a run made before rotation.
template["save_total_limit"] = saved.get("save_total_limit") if saved is not None else 2
write_generated_config(out, template)
print(f"wrote {out} (checkpoint every {template['save_steps']} optimizer steps)")
