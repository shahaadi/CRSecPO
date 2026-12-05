"""Run validation generation on saved checkpoints after the sweep trains."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
import json
import os
from pathlib import Path
import warnings

from .checkpoints import checkpoint_state
from .evaluation import (_backend_from_config, _verify_protocol, completed_validation_report, run_evaluation,
                         validate_test_rows, write_validation_counts)
from .inference import GenerationConfig, HFBackend, ModelSpec, _bind_adapter_to_base, adapter_content_sha256
from .json_io import atomic_write_json, has_stored_jsonl, load_json_records, sha256
from .progress import report, watch
from .prompts import RUBRIC, digest
from .v0_controls import VARIANTS as CONTROL_VARIANTS


def checkpoints_for_arm(arm, *, final_step_only=False):
    """Find scheduled checkpoints in scope and include the final export if distinct."""
    final = checkpoint_state(arm, resume=False)
    final_step = final["global_step"]
    if final_step != final["max_steps"]:
        raise ValueError(f"Training has not finished: {arm}")
    checkpoints = []
    for path in arm.glob("checkpoint-*"):
        suffix = path.name.removeprefix("checkpoint-")
        if not suffix.isascii() or not suffix.isdecimal():
            continue
        step = int(suffix)
        if final_step_only and step != final_step:
            continue
        if path.is_symlink():
            raise ValueError(f"Unexpected checkpoint symlink: {path}")
        # Final-only needs this adapter to identify the final report. Full
        # validation also verifies that every numbered checkpoint can resume.
        state = checkpoint_state(path, resume=not final_step_only)
        if state["global_step"] != step:
            raise ValueError(f"Checkpoint number differs from Trainer global_step: {path}")
        checkpoints.append((step, path))
    checkpoints.sort()
    if (not checkpoints or checkpoints[-1][0] != final_step
            or adapter_content_sha256(arm) != adapter_content_sha256(checkpoints[-1][1])):
        checkpoints.append((final_step, arm))
    return checkpoints


def arms_for_seed(root, seed, *, controls):
    for variant in ("v0", "v1", "v2", "v3", "v4"):
        for method in ("sft", "dpo", "crsecpo"):
            yield root / f"{variant}_{seed}" / "checkpoints" / method
    if controls:
        for variant in CONTROL_VARIANTS:
            yield root / f"v0_controls_{seed}" / "checkpoints" / variant


class ValidationModels:
    """Keep one frozen base resident while loading and unloading each saved adapter."""
    def __init__(self):
        self.key = self.base = self.defaults = self.prompt_cache = None

    @contextmanager
    def policy(self, spec, configuration, settings, adapter, progress_path, previous_lengths):
        from peft import PeftModel
        from ..training_cli import LoadedBaseDefaults, _load_tokenizer
        from .validation import ValidationPolicy, ValidationPromptCache

        dtype = settings["torch_dtype"]
        device = configuration.get("device", "cuda")
        key = (spec, dtype, device, settings["attention"])
        if self.key != key:
            self.base = None
            report(progress_path, "loading the frozen base for checkpoint validation")
            base = HFBackend(spec, device=device, dtype=dtype, attn_implementation=settings["attention"]).model
            self.defaults = LoadedBaseDefaults(spec.model_id, spec.model_revision,
                base.config._attn_implementation, deepcopy(base.generation_config),
                {name: deepcopy(getattr(base.config, name, None))
                 for name in ("use_cache", "pad_token_id", "bos_token_id", "eos_token_id")})
            self.prompt_cache = ValidationPromptCache(_load_tokenizer(settings["config"]))
            self.base, self.key = base, key
        report(progress_path, "loading saved adapter; fingerprinting the validation policy")
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*Found missing adapter keys while loading the checkpoint.*",
                                    category=UserWarning)
            adapted = PeftModel.from_pretrained(self.base, str(adapter), is_trainable=False,
                                               local_files_only=True)
        try:
            adapted.eval().requires_grad_(False)
            adapted._crsecpo_loaded_base_defaults = self.defaults
            policy = ValidationPolicy(adapted, self.prompt_cache.tokenizer, spec,
                settings["batch"], prompt_cache=self.prompt_cache,
                verify_batching=settings["verify"], length_bucketing=settings["bucket"],
                adaptive_batching=settings["adaptive"], previous_lengths=previous_lengths,
                progress_path=progress_path)
            yield policy
        finally:
            self.base = adapted.unload()


@watch("saved-checkpoint validation")
def evaluate_seed(root, seed, validation_path, output, *, controls=True, queue=None, final_only=False):
    from ..training_cli import parse_training_config
    from .grade_queue import submit
    from .validation import FrozenValidationJudge, _previous_validation_lengths, _validation_judge

    root, validation_path, output = map(Path, (root, validation_path, output))
    candidates = validate_test_rows(load_json_records(validation_path), split="validation")
    candidate_sha = sha256(validation_path)
    models = ValidationModels()
    api_judges = {}
    plan = []
    archive_pending = False
    for arm in arms_for_seed(root, seed, controls=controls):
        manifest = json.loads((arm / "training_manifest.json").read_bytes())
        config = parse_training_config(manifest["training_config"])
        if config.seed != seed or manifest.get("validation_candidates_sha256") != candidate_sha:
            raise ValueError(f"Validation data or seed does not match saved training: {arm}")
        judge_config = config.validation_judge_config
        if not judge_config:
            raise ValueError(f"Missing validation judge settings: {arm}")
        settings = {"batch": config.validation_generation_batch_size, "verify": config.validation_verify_batching,
                    "bucket": config.validation_length_bucketing, "adaptive": config.validation_adaptive_batching,
                    "torch_dtype": config.torch_dtype, "attention": config.attn_implementation}
        spec = ModelSpec.from_training_config(config)
        base = output / "eval" / arm.parent.parent.name / arm.name
        hosted = judge_config["judge_model"].get("provider") == "openai"
        standalone_judge = None
        saved = checkpoints_for_arm(arm, final_step_only=final_only)
        selected = saved[-1:] if final_only else saved
        report(arm, "checking the final adapter only" if final_only else f"checking {len(saved)} saved checkpoints")
        for step, checkpoint in selected:
            adapter, checksum, _, verify = _bind_adapter_to_base(spec, checkpoint, expected_adapter_sha256=None)
            key = digest("saved-checkpoint-validation-v1", checksum, candidate_sha,
                         spec.to_dict(), judge_config, settings)
            export_differs = checkpoint == arm and len(saved) > 1 and saved[-2][0] == step
            step_dir = (base / "final" if export_differs else base) / "validation" / f"step-{step:06}"
            destination = step_dir / key
            plan.append({"step": step, "checkpoint": checkpoint.relative_to(root).as_posix(),
                         "adapter_sha256": checksum, "report": destination.relative_to(output).as_posix()})
            if completed_validation_report(destination):
                _verify_protocol(destination)
                report(step_dir, "using saved checkpoint grades")
                continue
            # The grading worker can finish between two Drive syncs. Invalidate the
            # archival receipt before publishing any new outputs, including remotely.
            if not archive_pending:
                archive_pending = True
                receipt_dirs = [output]
                if (os.environ.get("DRIVE_BACKUP") and os.environ.get("WORK")
                        and Path(os.environ["WORK"]).resolve() == output.resolve()):
                    receipt_dirs.append(Path(os.environ["DRIVE_BACKUP"]))
                for directory in receipt_dirs:
                    for receipt in ("storage_finalized", "final_storage_finalized"):
                        (directory / receipt).unlink(missing_ok=True)
            if hosted and not queue:
                raise ValueError("API checkpoint validation needs its background grade queue")
            if hosted and has_stored_jsonl(destination / "validation_answers.json"):
                _verify_protocol(destination)
                report(step_dir, "reusing saved answers; queueing grades")
                submit(queue, destination, judge_config, validation=True)
                continue
            previous = _previous_validation_lengths(base / "validation", step) if settings["adaptive"] else {}
            with models.policy(spec, judge_config, {**settings, "config": config}, adapter, step_dir, previous) as policy:
                verify()
                if hosted:
                    judge_key = digest(judge_config["judge_model"], judge_config.get("judge_max_completion_tokens"))
                    if judge_key not in api_judges:
                        api_judges[judge_key] = _backend_from_config(judge_config, judge=True)
                    judge = api_judges[judge_key]
                elif standalone_judge is None:
                    judge = _validation_judge(judge_config, policy.model, spec)
                    if not isinstance(judge, FrozenValidationJudge):
                        standalone_judge = judge
                else:
                    judge = standalone_judge
                report(step_dir, f"generating answers for {len(candidates)} validation prompts")
                result = run_evaluation(candidates, {"validation": policy}, judge, destination,
                    rubric=judge_config.get("rubric", RUBRIC), seed=judge_config.get("seed", seed),
                    generation_config=GenerationConfig(**judge_config.get("generation", {})),
                    judge_config=GenerationConfig(**judge_config.get("judge_generation", {"temperature": 0})),
                    batch_size=config.validation_judge_batch_size, validation=True,
                    generation_batch_size=len(candidates) if policy.length_bucketing and settings["batch"] > 1 else None,
                    defer_grading=hosted, share_validation_inputs=hosted)
                if policy.observed_lengths:
                    atomic_write_json(destination / "length_hints.json", policy.observed_lengths)
            del judge, policy
            if hosted:
                report(step_dir, "answer snapshot saved; queueing checkpoint grades")
                submit(queue, destination, judge_config, validation=True)
            else:
                write_validation_counts(destination, result)
                report(step_dir, "checkpoint validation and grading saved")

    index = output / ("final_checkpoint_plan.json" if final_only else "checkpoint_plan.json")
    plan = {"seed": seed, "validation_candidates_sha256": candidate_sha, "checkpoints": plan}
    previous = json.loads(index.read_bytes()) if index.is_file() else None
    if previous != plan:
        if previous and any(entry["checkpoint"].startswith(f"v2_controls_{seed}/")
                            for entry in previous["checkpoints"]):
            atomic_write_json(index.with_name("v2_controls_" + index.name), previous)
        atomic_write_json(index, plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("validation", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--no-controls", action="store_true")
    parser.add_argument("--final-only", action="store_true", help="Validate only the finished adapter for each arm")
    parser.add_argument("--queue", default=os.environ.get("CRSECPO_CHECKPOINT_GRADE_QUEUE"))
    args = parser.parse_args()
    evaluate_seed(args.root, args.seed, args.validation, args.output,
                  controls=not args.no_controls, queue=args.queue, final_only=args.final_only)


if __name__ == "__main__":
    main()
