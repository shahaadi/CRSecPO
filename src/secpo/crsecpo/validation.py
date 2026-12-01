"""Record training progress and judge the current policy on validation targets."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import random
import tempfile

import numpy as np
import torch
from peft import get_peft_model_state_dict
from transformers import TrainerCallback

from .evaluation import _backend_from_config, grade_deferred_validation, run_evaluation
from .inference import GenerationConfig, HFBackend, ModelSpec
from .json_io import atomic_write_json
from .prompts import RUBRIC


class ValidationPolicy(HFBackend):
    """Score the already-loaded trainable policy without loading a second model."""

    def __init__(self, model, tokenizer, spec):
        self.model, self.tokenizer, self.spec = model, tokenizer, spec
        digest = hashlib.sha256()
        for name, tensor in sorted(get_peft_model_state_dict(model).items()):
            digest.update(name.encode() + b"\0")
            digest.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        self.fingerprint = {"validation_adapter_sha256": digest.hexdigest()}

    def _validate_backend_identity(self, request):
        if request.get("backend_identity") != self.fingerprint:
            raise ValueError("validation request does not identify the current policy")


class ProgressRecorder(TrainerCallback):
    def __init__(self, config, candidates):
        self.config = config
        self.candidates = candidates
        self.directory = Path(config.output_dir)
        self.judge = None
        self.executor = None
        self.pending = {}
        judge_config = config.validation_judge_config or {}
        self.async_grading = judge_config.get("judge_model", {}).get("provider") == "openai"
        self.batch_step = None
        self.batches = []

    def wrap(self, trainer_class):
        recorder = self

        class ObservedTrainer(trainer_class):
            def train(self, *args, **kwargs):
                try:
                    result = super().train(*args, **kwargs)
                except BaseException:
                    recorder.close(cancel=True)
                    raise
                recorder.close()
                return result

            def compute_loss(self, model, inputs, *args, **kwargs):
                result = super().compute_loss(model, inputs, *args, **kwargs)
                if self.is_in_train and model.training:
                    loss = result[0] if isinstance(result, tuple) else result
                    recorder.record_batch(self.state.global_step + 1, loss.detach().item())
                return result

        return ObservedTrainer

    def on_train_begin(self, args, state, control, **kwargs):
        archive = None
        for category in ("losses/microbatches", "losses/optimizer_steps", "validation"):
            for path in (self.directory / category).glob("step-*"):
                if int(path.stem.removeprefix("step-")) <= state.global_step:
                    continue
                if archive is None:
                    archive = Path(tempfile.mkdtemp(prefix="superseded-progress-", dir=self.directory))
                destination = archive / category / path.name
                destination.parent.mkdir(parents=True, exist_ok=True)
                path.rename(destination)
        if self.async_grading and self.config.validation_judge_steps:
            for path in sorted((self.directory / "validation").glob("step-*/*/validation_answers.json")):
                destination = path.parent
                self.submit_grading(destination)

    def submit_grading(self, destination):
        if destination in self.pending:
            return
        step_dir = destination.parent
        metrics = step_dir / "metrics.json"
        if metrics.exists() and json.loads(metrics.read_text()).get("adapter_sha256") == destination.name:
            return
        for path, future in list(self.pending.items()):
            if future.done():
                del self.pending[path]
                future.result()
        if self.judge is None:
            self.judge = _backend_from_config(self.config.validation_judge_config, judge=True)
        if self.executor is None:
            self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="validation-judge")
        self.pending[destination] = self.executor.submit(self.grade_snapshot, destination, self.judge)

    def grade_snapshot(self, destination, judge):
        report = grade_deferred_validation(destination, judge)
        self.write_counts(destination, report)

    def close(self, *, cancel=False):
        if self.executor is not None:
            self.executor.shutdown(wait=True, cancel_futures=cancel)
            self.executor = None
        try:
            if not cancel:
                for future in self.pending.values():
                    future.result()
        finally:
            self.pending.clear()

    def write_counts(self, destination, report):
        step_dir = destination.parent
        atomic_write_json(step_dir / "metrics.json", {
            "step": int(step_dir.name.removeprefix("step-")), "adapter_sha256": destination.name,
            **report["validation_counts"],
        })

    def record_batch(self, step, loss):
        if self.batch_step != step:
            self.batch_step, self.batches = step, []
        self.batches.append(loss if math.isfinite(loss) else None)
        atomic_write_json(self.directory / "losses" / "microbatches" / f"step-{step:06}.json",
                          {"step": step, "training_batch_losses": self.batches})

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        path = self.directory / "losses" / "optimizer_steps" / f"step-{state.global_step:06}.json"
        previous = json.loads(path.read_text()) if path.exists() else {"step": state.global_step}
        previous.update({key: value if math.isfinite(value) else None for key, value in logs.items()
                         if isinstance(value, (int, float))})
        atomic_write_json(path, previous)

    def on_evaluate(self, args, state, control, model=None, processing_class=None, **kwargs):
        step = state.global_step
        interval = self.config.validation_judge_steps
        if not self.candidates or not interval or step == 0 or (step % interval and step != state.max_steps):
            return
        config = self.config.validation_judge_config
        spec = ModelSpec(self.config.model_name_or_path, self.config.model_revision,
                         self.config.model_name_or_path, self.config.model_revision)
        policy = ValidationPolicy(model, processing_class, spec)
        step_dir = self.directory / "validation" / f"step-{step:06}"
        snapshot = policy.fingerprint["validation_adapter_sha256"]
        destination = step_dir / snapshot
        if self.async_grading and (destination / "validation_answers.json").is_file():
            self.submit_grading(destination)
            return
        python_state, numpy_state = random.getstate(), np.random.get_state()
        was_training = model.training
        devices = [model.device] if model.device.type == "cuda" else []
        try:
            with torch.random.fork_rng(devices=devices):
                if self.judge is None:
                    self.judge = _backend_from_config(config, judge=True)
                model.eval()
                report = run_evaluation(
                    self.candidates, {"validation": policy}, self.judge, destination,
                    rubric=config.get("rubric", RUBRIC), seed=config.get("seed", 42),
                    generation_config=GenerationConfig(**config.get("generation", {})),
                    judge_config=GenerationConfig(**config.get("judge_generation", {"temperature": 0})),
                    batch_size=self.config.validation_judge_batch_size, validation=True,
                    defer_grading=self.async_grading,
                )
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            model.train(was_training)
        if self.async_grading:
            self.submit_grading(destination)
        else:
            self.write_counts(destination, report)
