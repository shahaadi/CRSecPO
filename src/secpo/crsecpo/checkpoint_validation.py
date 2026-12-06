"""Run validation generation on saved checkpoints after the sweep trains."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from .checkpoints import checkpoint_state
from .evaluation import (_SavedModel, _backend_from_config, _verify_protocol, completed_validation_report, run_evaluation,
                         validate_test_rows)
from .heldout_config import heldout_config_for_arm
from .inference import GenerationConfig, ModelSpec, VLLMEvalAdapterPool, _bind_adapter_to_base, adapter_content_sha256
from .json_io import atomic_write_json, has_stored_jsonl, load_json_records, sha256
from .progress import report, watch
from .prompts import RUBRIC, digest
from .v0_controls import VARIANTS as CONTROL_VARIANTS


def checkpoints_for_arm(arm, *, final_step_only=False, expected_final_sha256=None):
    """Find scheduled checkpoints in scope and include the final export if distinct."""
    final = checkpoint_state(arm, resume=False)
    final_step = final["global_step"]
    if final_step != final["max_steps"]:
        raise ValueError(f"Training has not finished: {arm}")
    final_sha = adapter_content_sha256(arm)
    if expected_final_sha256 is not None and expected_final_sha256 != final_sha:
        raise ValueError(f"Final adapter differs from the published held-out checkpoint: {arm}")
    checkpoints = []
    for path in arm.glob("checkpoint-*"):
        suffix = path.name.removeprefix("checkpoint-")
        if not suffix.isascii() or not suffix.isdecimal():
            continue
        step = int(suffix)
        if final_step_only and step != final_step:
            continue
        if step > final_step:
            raise ValueError(f"Checkpoint step exceeds the final training step {final_step}: {path}")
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
            or final_sha != adapter_content_sha256(checkpoints[-1][1])):
        checkpoints.append((final_step, arm))
    return checkpoints


def arms_for_seed(root, seed, *, controls):
    for variant in ("v0", "v1", "v2", "v3", "v4"):
        for method in ("sft", "dpo", "crsecpo"):
            yield root / f"{variant}_{seed}" / "checkpoints" / method
    if controls:
        for variant in CONTROL_VARIANTS:
            yield root / f"v0_controls_{seed}" / "checkpoints" / variant


@watch("saved-checkpoint validation")
def evaluate_seed(root, seed, validation_path, output, *, controls=True, queue=None, final_only=False,
                  local_queue=None):
    """Collect validation using each arm's published held-out inference settings."""
    arms = {arm: heldout_config_for_arm(arm, seed) for arm in arms_for_seed(Path(root), seed, controls=controls)}
    if local_queue is not None:
        return _generate_reports(root, seed, validation_path, output, arms, queue, final_only, local_queue)

    # The sweep passes its own local queue. For a standalone call that also grades
    # on the GPU, let the vLLM process exit before allocating local judge weights.
    from .grade_queue import drain
    with TemporaryDirectory(prefix="crsecpo-local-validation-") as directory:
        local_queue = Path(directory)
        use_vllm = any(c.get("generation_backend") == "vllm" for c in arms.values())
        local_gpu = any(not c["judge_model"].get("provider") and c.get("judge_device", "cpu") != "cpu"
                        for c in arms.values())
        if use_vllm and local_gpu:
            command = [sys.executable, "-m", "secpo.crsecpo.checkpoint_validation", str(root), str(seed), str(validation_path),
                       str(output), "--local-queue", str(local_queue)]
            if not controls:
                command.append("--no-controls")
            if final_only:
                command.append("--final-only")
            if queue:
                command.extend(["--queue", str(queue)])
            subprocess.run(command, check=True)
        else:
            _generate_reports(root, seed, validation_path, output, arms, queue, final_only, local_queue)
        if any(local_queue.glob("*.job")):
            (local_queue / "finish").touch()
            drain(local_queue, local=True)


def _generate_reports(root, seed, validation_path, output, arms, queue, final_only, local_queue):
    from ..training_cli import parse_training_config
    from .grade_queue import submit

    root, validation_path, output = map(Path, (root, validation_path, output))
    candidates = validate_test_rows(load_json_records(validation_path), split="validation")
    candidate_sha = sha256(validation_path)
    pool = None
    api_judges = {}
    plan = []
    archive_pending = False
    for arm, applied in arms.items():
        manifest_bytes = (arm / "training_manifest.json").read_bytes()
        manifest = json.loads(manifest_bytes)
        manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
        config = parse_training_config(manifest["training_config"])
        if config.seed != seed or manifest.get("validation_candidates_sha256") != candidate_sha:
            raise ValueError(f"Validation data or seed does not match saved training: {arm}")
        spec = ModelSpec.from_training_config(config)
        if applied["model"] != spec.to_dict():
            raise ValueError(f"Held-out and training model or tokenizer differ: {arm}")
        # The exported adapter path is machine-specific. Bind this checkpoint's
        # actual content instead while retaining the held-out inference settings.
        settings = {k: v for k, v in applied.items() if k not in {"adapter_path", "adapter_sha256"}}
        decoding = GenerationConfig(**settings["generation"])
        judge_decoding = GenerationConfig(**settings["judge_generation"])
        backend_name = settings.get("generation_backend", "hf")
        batch_size = settings.get("eval_batch_size")
        hosted = settings["judge_model"].get("provider") == "openai"
        grade_queue = queue if hosted else local_queue
        base = output / "eval" / arm.parent.parent.name / arm.name
        saved = checkpoints_for_arm(arm, final_step_only=final_only, expected_final_sha256=applied.get("adapter_sha256"))
        selected = saved[-1:] if final_only else saved
        report(arm, f"checking {len(selected)} saved checkpoint(s) with held-out {backend_name} generation, "
                    f"max_new_tokens={decoding.max_new_tokens}")
        for step, checkpoint in selected:
            adapter, checksum, adapter_config, verify = _bind_adapter_to_base(spec, checkpoint, expected_adapter_sha256=None)
            key = digest("saved-checkpoint-validation-heldout-v2", checksum, candidate_sha, manifest_sha, settings)
            export_differs = checkpoint == arm and len(saved) > 1 and saved[-2][0] == step
            step_dir = (base / "final" if export_differs else base) / "validation" / f"step-{step:06}"
            destination = step_dir / key
            plan.append({"step": step, "checkpoint": checkpoint.relative_to(root).as_posix(),
                         "adapter_sha256": checksum, "report": destination.relative_to(output).as_posix()})
            if completed_validation_report(destination, refresh_receipt=True):
                _verify_protocol(destination)
                report(step_dir, "using saved checkpoint grades")
                continue
            if hosted and (worker := os.environ.get("CRSECPO_CHECKPOINT_GRADE_PID")):
                try:
                    os.kill(int(worker), 0)
                except ProcessLookupError as error:
                    raise RuntimeError("Validation grade worker exited. Check its error above and resume "
                                       "to reuse the saved answers.") from error
            # Invalidate receipts before publishing new outputs, including on Drive.
            if not archive_pending:
                archive_pending = True
                receipt_dirs = [output]
                if (os.environ.get("DRIVE_BACKUP") and os.environ.get("WORK")
                        and Path(os.environ["WORK"]).resolve() == output.resolve()):
                    receipt_dirs.append(Path(os.environ["DRIVE_BACKUP"]))
                for directory in receipt_dirs:
                    for receipt in ("storage_finalized", "final_storage_finalized"):
                        (directory / receipt).unlink(missing_ok=True)
            if grade_queue is None:
                raise ValueError("API checkpoint validation needs its background grade queue")
            if has_stored_jsonl(destination / "validation_answers.json"):
                _verify_protocol(destination)
                report(step_dir, "reusing saved answers; queueing grades")
            else:
                if backend_name == "vllm" and os.environ.get("EVAL_REUSE_VLLM", "1") == "1":
                    signature = (spec, settings.get("vllm_dtype", "bfloat16"),
                                 int(settings.get("vllm_max_model_len", 8192)),
                                 float(settings.get("vllm_gpu_memory_utilization", 0.9)), adapter_config["r"])
                    if pool is None or pool.signature != signature:
                        pool = VLLMEvalAdapterPool()
                else:
                    pool = None
                victim = {**settings, "adapter_path": str(adapter), "adapter_sha256": checksum}
                policy = _backend_from_config(victim, engine_pool=pool,
                                              training_evidence={"training_manifest_sha256": manifest_sha})
                for field, expected in settings.get("heldout_vllm_identity", {}).items():
                    actual = policy.fingerprint.get(field)
                    if actual != expected:
                        raise ValueError(f"Validation vLLM {field} differs from held-out evaluation for {arm}: "
                                         f"expected {expected!r}, got {actual!r}")
                verify()
                if hosted:
                    judge_key = digest(settings["judge_model"], settings.get("judge_max_completion_tokens"))
                    if judge_key not in api_judges:
                        api_judges[judge_key] = _backend_from_config(settings, judge=True)
                    judge = api_judges[judge_key]
                else:
                    judge = _SavedModel(ModelSpec(**settings["judge_model"]), None)
                report(step_dir, f"generating answers for {len(candidates)} validation prompts with {backend_name}, "
                                 f"max_new_tokens={decoding.max_new_tokens}")
                run_evaluation(candidates, {"validation": policy}, judge, destination,
                    rubric=settings.get("rubric", RUBRIC), seed=seed, generation_config=decoding,
                    judge_config=judge_decoding, batch_size=batch_size, validation=True,
                    defer_grading=True, share_validation_inputs=True)
                del policy
                report(step_dir, "answer snapshot saved; queueing grades")
            submit(grade_queue, destination, settings, validation=True)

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
    parser.add_argument("--local-queue", type=Path, help="Stage local judge jobs for grading after this process exits")
    args = parser.parse_args()
    evaluate_seed(args.root, args.seed, args.validation, args.output,
                  controls=not args.no_controls, queue=args.queue, final_only=args.final_only, local_queue=args.local_queue)


if __name__ == "__main__":
    main()
