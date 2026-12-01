"""Record training progress and judge the current policy on validation targets."""
from __future__ import annotations

from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import random

import numpy as np
import torch
from peft import get_peft_model_state_dict
from transformers import TrainerCallback

from .evaluation import (
    _backend_from_config, grade_deferred_validation, run_evaluation, write_validation_counts,
)
from .inference import (GenerationConfig, HFBackend, ModelSpec, load_pinned_tokenizer,
                        render_messages, validate_local_model_spec)
from .json_io import atomic_write_json, has_stored_jsonl
from .prompts import RUBRIC


class ValidationPromptCache:
    """A bounded, CPU-only cache tied to one tokenizer and training run."""

    def __init__(self, tokenizer, max_prompts=2048):
        if max_prompts < 0:
            raise ValueError("max_prompts must be nonnegative")
        self.tokenizer = tokenizer
        self.max_prompts = max_prompts
        self.renders = OrderedDict()
        self.encodings = OrderedDict()

    def _cached(self, store, key, build):
        if self.max_prompts == 0:
            return build()
        if key not in store:
            store[key] = build()
            if len(store) > self.max_prompts:
                store.popitem(last=False)
        else:
            store.move_to_end(key)
        return store[key]

    def render(self, messages):
        key = json.dumps(messages, sort_keys=True, ensure_ascii=False)
        return self._cached(self.renders, key, lambda: render_messages(self.tokenizer, messages))

    def encode(self, rendered):
        def build():
            encoded = self.tokenizer(rendered, return_tensors="pt", add_special_tokens=False)
            return {key: value.detach().cpu().clone() for key, value in encoded.items()}

        tensors = self._cached(self.encodings, rendered, build)
        return {key: value.clone() for key, value in tensors.items()}


class FrozenValidationJudge(HFBackend):
    """Run the synchronous local judge on its already-resident, adapter-free base."""

    def __init__(self, policy, spec, defaults):
        self.policy, self.model = policy, policy.get_base_model()
        self.spec, self.defaults = spec, defaults
        # The training tokenizer can have a different padding token or template.
        self.tokenizer = load_pinned_tokenizer(spec)
        render_messages(self.tokenizer, [{"role": "user", "content": "Ready?"}])

    def _validate_backend_identity(self, request):
        if request.get("backend_identity") is not None:
            raise ValueError("frozen base backend does not accept adapter identity")

    def __call__(self, request):
        was_training = self.policy.training
        previous_generation = self.model.generation_config
        previous_fields = {key: getattr(self.model.config, key) for key in self.defaults.config_fields}
        try:
            if was_training:
                self.policy.eval()
            with self.policy.disable_adapter():
                self.model.generation_config = self.defaults.generation
                for key, value in self.defaults.config_fields.items():
                    setattr(self.model.config, key, value)
                return super().__call__(request)
        finally:
            self.model.generation_config = previous_generation
            for key, value in previous_fields.items():
                setattr(self.model.config, key, value)
            if was_training:
                self.policy.train()


def _validation_judge(config, model, spec):
    defaults = getattr(model, "_crsecpo_loaded_base_defaults", None)
    if (defaults is not None and config.get("judge_model") == spec.to_dict()
            and (defaults.model_id, defaults.revision) == (spec.model_id, spec.model_revision)
            and not config.get("judge_adapter_path") and not config.get("judge_adapter_sha256")):
        from ..trainer import _stateless_llama_reference

        validate_local_model_spec(spec)
        if _stateless_llama_reference(model):
            base = model.get_base_model()
            device = torch.device(config.get("judge_device", "cpu"))
            if device.type == "cuda" and device.index is None and torch.cuda.is_available():
                device = torch.device("cuda", torch.cuda.current_device())
            dtype = {"float32": torch.float32, "float16": torch.float16,
                     "bfloat16": torch.bfloat16}.get(config.get("dtype"))
            source = Path(spec.model_id)
            pinned = (getattr(base.config, "_commit_hash", None) == spec.model_revision
                      or source.is_dir() and source.resolve().name == spec.model_revision)
            if (pinned and dtype is not None and device.type in {"cpu", "cuda"}
                    and base.config._attn_implementation == defaults.attention
                    and not any(getattr(module, "merged", False) for module in base.modules())
                    and all(parameter.device == device and parameter.dtype == dtype
                            for name, parameter in base.named_parameters() if "lora_" not in name)):
                return FrozenValidationJudge(model, spec, defaults)
    return _backend_from_config(config, judge=True)


class ValidationBatchCapacity:
    """Grow a GPU validation batch conservatively, then stop growing on OOM."""

    def __init__(self, initial, device, *, adaptive):
        self.size = initial
        self.device = device
        self.adaptive = adaptive and device.type == "cuda"
        self.successes = 0

    def succeeded(self, count):
        if not self.adaptive or count != self.size:
            return
        self.successes += 1
        if self.successes < 2:
            return
        self.successes = 0
        free, total = torch.cuda.mem_get_info(self.device)
        # Torch can reuse its own reserved-but-unallocated blocks.
        reusable = torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device)
        gib = 1024 ** 3
        ceiling = 32 if total >= 70 * gib else (16 if total >= 35 * gib else 8)
        if self.size < ceiling and free + reusable >= max(2 * gib, total // 10):
            self.size = min(ceiling, self.size * 2)

    def oom(self, count):
        self.size = min(self.size, max(1, count // 2))
        self.adaptive = False


def _release_error_frames(error):
    """Keep the reported exception and its causes without pinning model tensors."""
    pending = [error]
    seen = set()
    while pending:
        exc = pending.pop()
        if id(exc) in seen:
            continue
        seen.add(id(exc))
        exc.__traceback__ = None
        pending.extend(other for other in (exc.__cause__, exc.__context__) if other is not None)
        if isinstance(exc, BaseExceptionGroup):
            pending.extend(exc.exceptions)
    return error


class ValidationPolicy(HFBackend):
    """Score the already-loaded trainable policy without loading a second model."""

    def __init__(self, model, tokenizer, spec, generation_batch_size=1, *,
                 prompt_cache=None, verify_batching=False, length_bucketing=False, adaptive_batching=False,
                 previous_lengths=None):
        self.model, self.tokenizer, self.spec = model, tokenizer, spec
        self.generation_batch_size = generation_batch_size
        if prompt_cache is not None and prompt_cache.tokenizer is not tokenizer:
            raise ValueError("validation prompt cache belongs to a different tokenizer")
        self.prompt_cache = prompt_cache
        self.length_bucketing = length_bucketing
        self.adaptive_batching = adaptive_batching and length_bucketing
        self.previous_lengths = previous_lengths or {}
        self.observed_lengths = {}
        self._verify_batching = verify_batching
        self._verified_size = 0
        self.capacity = ValidationBatchCapacity(generation_batch_size, model.device, adaptive=self.adaptive_batching)
        self._batch_verified = None if verify_batching else True
        self._mixed_verified = self._batch_verified
        digest = hashlib.sha256()
        for name, tensor in sorted(get_peft_model_state_dict(model).items()):
            digest.update(name.encode() + b"\0")
            digest.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
        self.fingerprint = {"validation_adapter_sha256": digest.hexdigest()}
        if generation_batch_size > 1:
            self.fingerprint["validation_generation_batch_size"] = generation_batch_size
            if length_bucketing:
                self.fingerprint["validation_length_bucketing"] = "left-padding-v1"
            if self.adaptive_batching:
                self.fingerprint["validation_adaptive_batching"] = "gpu-headroom-and-decode-length-v1"
            if verify_batching:
                self.fingerprint["validation_batch_check"] = (
                    "first-batch-and-mixed-length-v1" if length_bucketing else "first-compatible-group-v1")

    def _render_prompt(self, messages):
        return (super()._render_prompt(messages) if self.prompt_cache is None
                else self.prompt_cache.render(messages))

    def _encode_prompt(self, rendered):
        return (super()._encode_prompt(rendered) if self.prompt_cache is None
                else self.prompt_cache.encode(rendered))

    @property
    def generate_many(self):
        if self.generation_batch_size <= 1:
            raise AttributeError("serial validation policy")
        return self._generate_batch

    def _generate_batch(self, requests):
        """Batch only matching greedy requests; retain per-request seeds for sampling."""
        from transformers import set_seed

        results = [None] * len(requests)
        groups = defaultdict(list)

        def serial(index):
            try:
                results[index] = self(requests[index])
            except Exception as error:
                results[index] = _release_error_frames(error)

        for index, request in enumerate(requests):
            if self._batch_verified is False or request["temperature"] != 0:
                serial(index)
                continue
            try:
                encoded, width = self._prepare_request(request)
            except Exception as error:
                results[index] = _release_error_frames(error)
            else:
                keys = tuple(sorted(encoded))
                # Only pad the standard decoder-only encoding.
                pad = (self.length_bucketing and keys == ("attention_mask", "input_ids")
                       and encoded["attention_mask"].shape == encoded["input_ids"].shape
                       and bool((encoded["attention_mask"] == 1).all()))
                groups[None if pad else width, request["max_new_tokens"], request["seed"], keys].append(
                    (index, encoded, width))

        def generate_chunk(chunk, keys, seed):
            if len(chunk) == 1 or self._batch_verified is False:
                for index, _, _ in chunk:
                    serial(index)
                return
            width = max(length for _, _, length in chunk)
            mixed = any(length != width for _, _, length in chunk)
            inputs = None
            try:
                options, stops = self._generation_options(requests[chunk[0][0]])
                inputs = {
                    key: torch.cat([
                        torch.nn.functional.pad(encoded[key], (width - length, 0),
                            value=options["pad_token_id"] if key == "input_ids" else 0)
                        if length != width else encoded[key] for _, encoded, length in chunk
                    ]).to(self.model.device) for key in keys
                }
                set_seed(seed)
                with torch.inference_mode():
                    output = self.model.generate(**inputs, **options)
                tokens_by_row = output[:, width:].tolist()
                del output
                if len(tokens_by_row) != len(chunk):
                    raise ValueError("validation generation returned the wrong number of responses")
            except Exception as error:
                oom = isinstance(error, torch.OutOfMemoryError)
            else:
                del inputs
                for (index, _, length), tokens in zip(chunk, tokens_by_row, strict=True):
                    count = next((i + 1 for i, token in enumerate(tokens) if token in stops), len(tokens))
                    try:
                        results[index] = self._decode_response(requests[index], length, tokens[:count], stops)
                    except Exception as error:
                        results[index] = _release_error_frames(error)
                new_size = (self.adaptive_batching and self._verify_batching and
                            len(chunk) > self._verified_size)
                if self._batch_verified is None or (mixed and self._mixed_verified is None) or new_size:
                    probe = (chunk[0], chunk[-1]) if self.adaptive_batching else chunk
                    batched = [results[index] for index, _, _ in probe]
                    for index, _, _ in probe:
                        serial(index)
                    matches = (not any(isinstance(item, Exception) for item in batched)
                               and batched == [results[index] for index, _, _ in probe])
                    self._batch_verified = matches
                    if matches:
                        self._verified_size = max(self._verified_size, len(chunk))
                    else:
                        probed = {row[0] for row in probe}
                        for index, _, _ in chunk:
                            if index not in probed:
                                serial(index)
                    if mixed:
                        self._mixed_verified = matches
                if self._batch_verified is not False and not any(
                        isinstance(results[index], Exception) for index, _, _ in chunk):
                    self.capacity.succeeded(len(chunk))
                return
            del inputs
            if oom:
                torch.cuda.empty_cache()
                self.capacity.oom(len(chunk))
                return len(chunk) // 2
            for index, _, _ in chunk:
                serial(index)

        for (exact_width, max_tokens, seed, keys), group in groups.items():
            if exact_width is None:
                group.sort(key=lambda row: row[2])
            sort_by_decode = self.adaptive_batching and bool(self.previous_lengths)
            if sort_by_decode:
                # Build length-bounded prompt windows first, so sorting by predicted
                # decode length cannot substantially increase prompt padding.
                windows = []
                for row in group:
                    if not windows or (exact_width is None and
                            row[2] - windows[-1][0][2] > max(32, windows[-1][0][2] // 4)):
                        windows.append([])
                    windows[-1].append(row)
                for window in windows:
                    def predicted(row):
                        return self.previous_lengths.get(requests[row[0]].get("sample_id"))
                    known = sorted(value for row in window if (value := predicted(row)) is not None)
                    fallback = known[len(known) // 2] if known else max_tokens
                    window.sort(key=lambda row: predicted(row) or fallback)
            else:
                windows = [group]
            for window in windows:
                offset = 0
                while offset < len(window):
                    end = min(offset + self.capacity.size, len(window))
                    if exact_width is None and not sort_by_decode:
                        width = window[offset][2]
                        while end > offset + 1 and window[end - 1][2] - width > max(32, width // 4):
                            end -= 1
                    pending = [window[offset:end]]
                    while pending:
                        chunk = pending.pop()
                        midpoint = generate_chunk(chunk, keys, seed)
                        if midpoint:
                            # Retry the left half first. An explicit stack lets
                            # successful results go as soon as the caller is done.
                            pending.extend((chunk[midpoint:], chunk[:midpoint]))
                    offset = end
        if self.adaptive_batching:
            for request, response in zip(requests, results, strict=True):
                if isinstance(response, dict) and request.get("sample_id") and response.get("output_tokens", 0) > 0:
                    self.observed_lengths[request["sample_id"]] = response["output_tokens"]
        return results

    def _validate_backend_identity(self, request):
        if request.get("backend_identity") != self.fingerprint:
            raise ValueError("validation request does not identify the current policy")


def _previous_validation_lengths(root, step):
    # Check the adjacent step first, then search earlier judged steps.
    # Hints can be sparse after a restart or with a longer grading interval.
    def hint_file(directory):
        return max(directory.glob("*/length_hints.json"), default=None)

    last_step = root / f"step-{step - 1:06}"
    previous = hint_file(last_step)
    if previous is None:
        earlier = []
        for directory in root.glob("step-*"):
            number = directory.name.removeprefix("step-")
            if directory != last_step and number.isascii() and number.isdecimal() and int(number) < step:
                earlier.append((int(number), directory))
        for _, directory in sorted(earlier, reverse=True):
            previous = hint_file(directory)
            if previous is not None:
                break
    if previous is not None:
        try:
            stored = json.loads(previous.read_bytes())
            if isinstance(stored, dict):
                return {key: value for key, value in stored.items() if type(value) is int and value > 0}
        except (OSError, ValueError):
            pass  # A scheduling hint is optional, unlike the answer journal.
    return {}


class ProgressRecorder(TrainerCallback):
    def __init__(self, config, candidates):
        self.config = config
        self.candidates = candidates
        self.directory = Path(config.output_dir)
        self.judge = None
        self.executor = None
        self.background_judge = None
        self.pending = {}
        self.validation_prompt_cache = None
        judge_config = config.validation_judge_config or {}
        self.async_grading = judge_config.get("judge_model", {}).get("provider") == "openai"
        self.batch_step = None
        self.batches = []

    def wrap(self, trainer_class):
        recorder = self

        class ObservedTrainer(trainer_class):
            def train(self, *args, **kwargs):
                eval_on_start = self.args.eval_on_start
                try:
                    result = super().train(*args, **kwargs)
                except BaseException:
                    recorder.close(cancel=True)
                    raise
                finally:
                    self.args.eval_on_start = eval_on_start
                recorder.close()
                return result

            def compute_loss(self, model, inputs, *args, **kwargs):
                result = super().compute_loss(model, inputs, *args, **kwargs)
                if self.is_in_train and model.training:
                    loss = result[0] if isinstance(result, tuple) else result
                    recorder.record_batch(self.state.global_step + 1, loss)
                return result

        return ObservedTrainer

    def on_train_begin(self, args, state, control, **kwargs):
        step = state.global_step
        self.recover_progress(step)
        if step > 0 and getattr(args, "eval_on_start", False):
            saved = self.directory / "losses" / "optimizer_steps" / f"step-{step:06}.json"
            if saved.is_file():
                record = json.loads(saved.read_bytes())
                loss = record.get("eval_loss")
                if (record.get("step") == step and type(loss) in (float, int) and math.isfinite(loss)
                        and any(row.get("step") == step and row.get("eval_loss") == loss
                                for row in reversed(state.log_history))):
                    # The restored checkpoint and the per-step log agree. Run
                    # the safety callback so a missing snapshot can still heal.
                    self.on_evaluate(args, state, control, **kwargs)
                    args.eval_on_start = False

    def recover_progress(self, global_step):
        self.batch_step, self.batches = None, []
        from .sweep_storage import archive_superseded_steps
        work, backup = os.environ.get("WORK"), os.environ.get("DRIVE_BACKUP")
        backup_arm = None
        if work and backup and self.directory.resolve().parent == (Path(work) / "checkpoints").resolve():
            backup_arm = Path(backup) / "checkpoints" / self.directory.name
        archive_superseded_steps(self.directory, global_step, backup_arm)
        if self.async_grading and self.config.validation_judge_steps:
            from .grade_queue import validation_snapshot_directories
            for destination in validation_snapshot_directories(self.directory):
                self.submit_grading(destination)

    def submit_grading(self, destination):
        if destination in self.pending:
            return
        step_dir = destination.parent
        metrics = step_dir / "metrics.json"
        if metrics.exists() and json.loads(metrics.read_text()).get("adapter_sha256") == destination.name:
            return
        if queue := os.environ.get("CRSECPO_VALIDATION_GRADE_QUEUE"):
            from .grade_queue import submit
            submit(queue, destination, self.config.validation_judge_config, validation=True)
            return
        for path, future in list(self.pending.items()):
            if future.done():
                del self.pending[path]
                future.result()
        if self.executor is None:
            self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="validation-judge")
        self.pending[destination] = self.executor.submit(self.grade_snapshot, destination)

    def grade_snapshot(self, destination):
        # A cached judge owns a SQLite connection tied to its creating thread.
        if self.background_judge is None:
            self.background_judge = _backend_from_config(self.config.validation_judge_config, judge=True)
        report = grade_deferred_validation(destination, self.background_judge)
        write_validation_counts(destination, report)

    def close(self, *, cancel=False):
        if self.executor is not None:
            self.executor.shutdown(wait=True, cancel_futures=cancel)
            self.executor = None
            self.background_judge = None
        try:
            if not cancel:
                for future in self.pending.values():
                    future.result()
        finally:
            self.pending.clear()

    def record_batch(self, step, loss):
        if self.batch_step is not None and self.batch_step != step:
            raise RuntimeError("previous optimizer step's microbatch losses were not flushed")
        self.batch_step = step
        # Only retain the scalar, not its graph or mutable Trainer storage.
        value = loss.detach().clone() if torch.is_tensor(loss) else torch.tensor(loss, dtype=torch.float64)
        self.batches.append(value.reshape(()))

    def on_step_end(self, args, state, control, **kwargs):
        if not self.batches:
            return
        step = state.global_step
        if self.batch_step != step:
            raise RuntimeError("microbatch losses do not match the completed optimizer step")
        # One device-to-host transfer and one atomic write per optimizer update.
        values = torch.stack(self.batches).cpu().tolist()
        atomic_write_json(self.directory / "losses" / "microbatches" / f"step-{step:06}.json",
                          {"step": step, "training_batch_losses": [
                              value if math.isfinite(value) else None for value in values]})
        self.batch_step, self.batches = None, []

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
        spec = ModelSpec.from_training_config(self.config)
        if self.validation_prompt_cache is None or self.validation_prompt_cache.tokenizer is not processing_class:
            self.validation_prompt_cache = ValidationPromptCache(processing_class)
        adaptive = getattr(self.config, "validation_adaptive_batching", False)
        previous_lengths = _previous_validation_lengths(self.directory / "validation", step) if adaptive else {}
        policy = ValidationPolicy(model, processing_class, spec,
                                  getattr(self.config, "validation_generation_batch_size", 1),
                                  prompt_cache=self.validation_prompt_cache,
                                  verify_batching=getattr(self.config, "validation_verify_batching", False),
                                  length_bucketing=getattr(self.config, "validation_length_bucketing", False),
                                  adaptive_batching=adaptive, previous_lengths=previous_lengths)
        step_dir = self.directory / "validation" / f"step-{step:06}"
        snapshot = policy.fingerprint["validation_adapter_sha256"]
        destination = step_dir / snapshot
        if self.async_grading and has_stored_jsonl(destination / "validation_answers.json"):
            self.submit_grading(destination)
            return
        python_state, numpy_state = random.getstate(), np.random.get_state()
        was_training = model.training
        devices = [] if model.device.type == "cpu" else [model.device]
        try:
            with torch.random.fork_rng(devices=devices, device_type=model.device.type):
                if self.judge is None:
                    self.judge = _validation_judge(config, model, spec)
                model.eval()
                report = run_evaluation(
                    self.candidates, {"validation": policy}, self.judge, destination,
                    rubric=config.get("rubric", RUBRIC), seed=config.get("seed", 42),
                    generation_config=GenerationConfig(**config.get("generation", {})),
                    judge_config=GenerationConfig(**config.get("judge_generation", {"temperature": 0})),
                    batch_size=self.config.validation_judge_batch_size, validation=True,
                    generation_batch_size=len(self.candidates) if (
                        policy.length_bucketing and policy.generation_batch_size > 1) else None,
                    defer_grading=self.async_grading, share_validation_inputs=self.async_grading,
                )
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            model.train(was_training)
        if policy.observed_lengths:
            atomic_write_json(destination / "length_hints.json", policy.observed_lengths)
        if self.async_grading:
            self.submit_grading(destination)
        else:
            write_validation_counts(destination, report)
