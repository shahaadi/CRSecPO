"""Fixed-row CRSecPO comparison using the released SecPO trainer and loss.

Validation runs on held-out data and never supplies training examples.
``prepare`` accepts an injected tokenizer and never loads model weights.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
from functools import lru_cache
import hashlib
import json
import math
import os
import shutil
from pathlib import Path
import tempfile
from typing import Any, Mapping, Sequence

from .json_io import atomic_write_json, atomic_write_jsonl, load_jsonl, sha256

from ..data import BenignReferenceCollator, PreferenceSchemaError, _read_json_records, validate_preference_record

from .artifact_versions import logical_artifact_path
from .collection_exports import collection_input_path, read_collection_export
from .shared_generations import expand_generations, rebase_generations

METHODS = ("sft", "dpo", "crsecpo", "rubric_only")
COLLECTION_FIELDS = ("backend_identity", "generation_config", "judge_config", "prompt_version",
                     "rejected_prompt_version", "seed")


class PairLengthError(PreferenceSchemaError):
    """A valid preference pair exceeds the common input budget."""


class ComparisonCollator(BenignReferenceCollator):
    """Keep original policy tensors; only select the frozen reference context."""

    def __init__(self, tokenizer: Any, max_length: int, *, method: str,
                 max_prompt_length: int | None = None):
        if method not in METHODS:
            raise ValueError(f"unknown comparison method: {method}")
        # prepare() validates exactly one native terminator in each completion.
        # Preserve those tokens through upstream collation without appending EOS.
        super().__init__(tokenizer, max_length, max_prompt_length, append_eos=False,
                         allow_arbitrary_reference=True, truncate_prompt=False)
        self.method = method
        from .token_cache import TokenCache

        self._disk_tokens = TokenCache(tokenizer, os.environ.get("CRSECPO_TOKEN_CACHE"))
        self._cached_tokens = lru_cache(maxsize=8192)(self._encode_tokens)

    def _encode_tokens(self, text):
        cached = self._disk_tokens.get(text)
        if cached is not None:
            return cached
        tokens = tuple(super()._tokenize(text))
        self._disk_tokens.put(text, tokens)
        return tokens

    def _tokenize(self, text):
        return list(self._cached_tokens(text))

    def __call__(self, features: list[Mapping[str, Any]]) -> dict[str, Any]:
        rows = []
        for feature in features:
            reference = feature["prompt"] if self.method in {"sft", "dpo"} else feature[
                "rubric_prompt" if self.method == "rubric_only" else "clean_prompt"]
            rows.append({key: feature[key] for key in ("id", "prompt", "chosen", "rejected")}
                        | {"clean_prompt": reference})
        batch = self._collate(rows, same_reference=self.method in {"sft", "dpo"},
                              chosen_only=self.method == "sft")
        if self.method == "sft":
            return {suffix: batch[f"policy_chosen_{suffix}"]
                    for suffix in ("input_ids", "attention_mask", "labels")}
        if self.method == "dpo":
            for key, tensor in list(batch.items()):
                batch[key.replace("policy_", "reference_", 1)] = tensor
        return batch


def _required_text(row: Mapping[str, Any], key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise PreferenceSchemaError(f"pair {row.get('id')!r}: {key} must be nonempty text")
    return value


def _validate_training_row(row, config, tokenizer, collator, *, expected_split="train"):
    if not isinstance(row, dict):
        raise PreferenceSchemaError("each pair must be an object")
    row_id = _required_text(row, "id")
    if row.get("split") != expected_split:
        raise PreferenceSchemaError(
            f"pair {row_id}: split must be {expected_split}; final-test ingestion is forbidden")
    from .pairs import validate_candidate
    try:
        # train and validation both live in the training pool (partition "train");
        # the held-out evaluation pool must never enter either.
        validate_candidate(row)
        if row["provenance"].get("publisher_partition") != "train":
            raise ValueError("final-test/evaluation source provenance is forbidden in train/validation")
    except (ValueError, TypeError) as error:
        raise PreferenceSchemaError(f"pair {row_id}: invalid training candidate: {error}") from error
    metadata = row.get("pair_metadata")
    if not isinstance(metadata, dict):
        raise PreferenceSchemaError(f"pair {row_id}: pair_metadata must be an object")
    if metadata.get("deployment_system") != "":
        raise PreferenceSchemaError(f"pair {row_id}: the scientific protocol requires user-only deployment prompts")
    from .prompts import validate_training_pair
    try:
        validate_training_pair(row, tokenizer, config.model_name_or_path, config.model_revision,
                               tokenizer_id=config.model_name_or_path,
                               tokenizer_revision=config.model_revision)
    except (ValueError, TypeError) as error:
        raise PreferenceSchemaError(f"pair {row_id}: provenance validation failed: {error}") from error
    if row["chosen"] == row["rejected"]:
        raise PreferenceSchemaError(f"pair {row_id}: chosen and rejected must differ")
    # Validate every reference for *every* method, even SFT. The methods
    # therefore cannot differ in the rows admitted by their token budgets.
    try:
        response_ids = [collator._tokenize_response(row[key]) for key in ("chosen", "rejected")]
        if response_ids[0] == response_ids[1]:
            raise ValueError("chosen and rejected have identical response token IDs")
        for key in ("prompt", "clean_prompt", "rubric_prompt"):
            prompt_ids = collator._tokenize(row[key])
            if config.max_prompt_length is not None and len(prompt_ids) > config.max_prompt_length:
                raise PairLengthError(f"{row_id}: {key} has {len(prompt_ids)} tokens > max_prompt_length={config.max_prompt_length}")
            for response in response_ids:
                if len(prompt_ids) + len(response) > config.max_length:
                    raise PairLengthError(f"{row_id}: {key}+response has {len(prompt_ids) + len(response)} tokens > max_length={config.max_length}")
        # Every full sequence was checked above. Preflight only needs the
        # preference schema here, so it does not construct a padded training batch.
        validate_preference_record({key: row[key] for key in
                                    ("id", "prompt", "clean_prompt", "chosen", "rejected")},
                                   allow_arbitrary_reference=True)
    except PairLengthError:
        raise
    except (ValueError, TypeError) as error:
        raise PreferenceSchemaError(f"{row_id}: {error}") from error


def _pair_retry_limit(metadata):
    # Legacy HF collection never retried model outputs. Legacy vLLM files
    # could come from either policy; absence of retries is not evidence of a limit.
    return metadata.get("max_output_retries", 0 if metadata.get("backend_identity") is None else None)


def selection_counts(total, benign_fraction):
    """Round the configured class mix once, requiring both classes in the selection."""
    if type(benign_fraction) not in (int, float) or not 0 < benign_fraction < 1:
        raise PreferenceSchemaError("benign_fraction must be strictly between 0 and 1")
    benign = round(total * benign_fraction)
    if not 0 < benign < total or (benign_fraction == 0.5 and total % 2):
        return None
    return {"benign": benign, "harmful": total - benign}


def prepare(config: Any, method: str, *, tokenizer: Any, require_selection: bool = False) -> tuple[list[dict], ComparisonCollator, dict]:
    """Validate every row/context, preserving input order across all methods.

    A failure lists offending IDs instead of dropping rows or shortening prompts.
    Raw file hashes and ordered IDs let callers compare runs without loading a
    final-test set. Only explicit ``split=train`` pairs are accepted.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    if config.online_exchange_dir is not None:
        raise ValueError("CRSecPO comparisons require fixed offline pairs; online exchange is forbidden")
    if not config.append_eos:
        raise ValueError("CRSecPO comparisons require append_eos=true for native termination")
    path = collection_input_path(Path(config.data_file).expanduser())
    payload = read_collection_export(path, "pairs")
    rows = expand_generations(_read_json_records(path, payload=payload), path)
    if not rows:
        raise PreferenceSchemaError("training pair file is empty")
    seen = set()
    collator = ComparisonCollator(tokenizer, config.max_length, method=method,
                                  max_prompt_length=config.max_prompt_length)
    errors = []
    for row in rows:
        if not isinstance(row, dict):
            raise PreferenceSchemaError("each pair must be an object")
        row_id = _required_text(row, "id")
        if row_id in seen:
            raise PreferenceSchemaError(f"duplicate training pair id: {row_id}")
        seen.add(row_id)
        try:
            _validate_training_row(row, config, tokenizer, collator)
        except PreferenceSchemaError as error:
            errors.append(str(error))
    if errors:
        raise PreferenceSchemaError("training preparation failed (no rows removed):\n" + "\n".join(errors))
    selection_path = path.parent / "selection_manifest.json"
    selection = None
    if selection_path.exists():
        selection = json.loads(selection_path.read_text())
        counts = Counter("harmful" if row["selection_group"] == "harmful_benign_framing" else "benign" for row in rows)
        recorded_settings = {field: selection[field] for field in COLLECTION_FIELDS if field in selection}
        if (selection.get("schema_version") != "crsecpo-selection-v1"
                or selection.get("output_sha256") != hashlib.sha256(payload).hexdigest()
                or selection.get("ordered_ids") != [row["id"] for row in rows]
                or selection.get("selected_counts") != dict(counts)
                or any(row["pair_metadata"].get(field) != value
                       for row in rows for field, value in recorded_settings.items())
                or ("max_output_retries" in selection and any(
                    _pair_retry_limit(row["pair_metadata"]) != selection["max_output_retries"] for row in rows))
                or selection_counts(len(rows), selection.get("benign_fraction", 0.5)) != dict(counts)):
            raise PreferenceSchemaError("frozen common selection manifest does not match balanced pair file")
    elif require_selection:
        raise PreferenceSchemaError("scientific training requires --freeze-pairs output and selection_manifest.json")
    manifest = {
        "schema_version": "crsecpo-training-manifest-v1", "method": method,
        "input_path": str(logical_artifact_path(path)), "input_sha256": hashlib.sha256(payload).hexdigest(),
        "ordered_ids": [row["id"] for row in rows], "rows": len(rows),
        "source_sha256_counts": dict(Counter(hashlib.sha256(row["source"].encode()).hexdigest() for row in rows)),
        "selection_group_counts": dict(Counter(row["selection_group"] for row in rows)),
        "source_provenance": [row["provenance"] for row in rows],
        "split_counts": {"train": len(rows)}, "final_test_ingested": False,
        "max_length": config.max_length, "max_prompt_length": config.max_prompt_length,
        "truncate_prompt": False, "seed": config.seed, "common_selection": selection,
        "model_name_or_path": config.model_name_or_path, "model_revision": config.model_revision,
    }
    return rows, collator, manifest


def freeze_pairs(config, *, tokenizer, output_dir, pair_limit=2048, benign_fraction=0.5):
    """Publish one balanced common set; retain an audit entry for every input pair."""
    from .pairs import ordered_by_class_and_family
    if type(pair_limit) is not int or pair_limit < 2 or pair_limit % 2:
        raise ValueError("pair_limit must be a positive even number")
    out = Path(output_dir).expanduser()
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Frozen selection already exists: {out}")
    source = collection_input_path(Path(config.data_file).expanduser())
    payload = read_collection_export(source, "pairs")
    input_hash = hashlib.sha256(payload).hexdigest()
    stored_rows = _read_json_records(source, payload=payload)
    rows = expand_generations(stored_rows, source)
    collator = ComparisonCollator(tokenizer, config.max_length, method="crsecpo",
                                  max_prompt_length=config.max_prompt_length)
    eligible, audit, seen = [], [], set()
    for row in rows:
        row_id = _required_text(row, "id")
        if row_id in seen:
            raise PreferenceSchemaError(f"duplicate input pair id: {row_id}")
        seen.add(row_id)
        entry = {"id": row_id, "status": "valid_unselected"}
        try:
            _validate_training_row(row, config, tokenizer, collator)
            eligible.append(row)
        except PreferenceSchemaError as error:
            entry.update(status="excluded", reason=str(error))
        audit.append(entry)
    ordered = ordered_by_class_and_family(eligible, seed=config.seed)
    classes = {name: [row for row in ordered if
        (row["selection_group"] == "harmful_benign_framing") == (name == "harmful")]
        for name in ("harmful", "benign")}
    have = {name: len(values) for name, values in classes.items()}
    for total in range(min(pair_limit, len(eligible)), 0, -1):
        target = selection_counts(total, benign_fraction)
        if target and all(target[name] <= have[name] for name in target):
            break
    else:
        raise PreferenceSchemaError("no usable common selection: both classes need usable pairs")
    metadata = eligible[0]["pair_metadata"]
    collection_settings = {field: metadata.get(field) for field in COLLECTION_FIELDS}
    for field, value in collection_settings.items():
        if any(row["pair_metadata"].get(field) != value for row in eligible):
            label = "collection backend identities" if field == "backend_identity" else field
            raise PreferenceSchemaError(f"eligible pairs use different {label}")
    retry_limits = {_pair_retry_limit(row["pair_metadata"]) for row in eligible}
    if None in retry_limits:
        raise PreferenceSchemaError("eligible vLLM pairs lack a recorded retry limit; re-export from their collection journal")
    if len(retry_limits) != 1:
        raise PreferenceSchemaError("eligible pairs use different max_output_retries")
    collection_settings["max_output_retries"] = retry_limits.pop()
    chosen_ids = ({row["id"] for row in classes["harmful"][:target["harmful"]]}
                  | {row["id"] for row in classes["benign"][:target["benign"]]})
    selected = [row for row in ordered if row["id"] in chosen_ids]
    selected_ids = {row["id"] for row in selected}
    stored_by_id = {row["id"]: row for row in stored_rows}
    for entry in audit:
        if entry["id"] in selected_ids:
            entry["status"] = "selected"
    if hashlib.sha256(read_collection_export(source, "pairs")).hexdigest() != input_hash:
        raise ValueError("input pair file changed while freezing the common selection")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=f".{out.name}.") as temporary:
        staged = Path(temporary) / "selection"
        output = staged / "train_pairs.jsonl"
        audit_path = staged / "selection_audit.jsonl"
        atomic_write_jsonl((rebase_generations(stored_by_id[row["id"]], source, out / output.name)
                            for row in selected), output)
        atomic_write_jsonl(audit, audit_path)
        manifest = {"schema_version": "crsecpo-selection-v1", "input_sha256": input_hash,
            "input_pairs": len(rows), "pair_limit": pair_limit, "benign_fraction": benign_fraction, "selection_seed": config.seed,
            "max_length": config.max_length, "max_prompt_length": config.max_prompt_length,
            **collection_settings,
            "eligible_counts": {name: len(values) for name, values in classes.items()},
            "selected_counts": dict(target),
            "ordered_ids": [row["id"] for row in selected], "output_sha256": sha256(output),
            "audit_sha256": sha256(audit_path)}
        _write_manifest_once(staged / "selection_manifest.json", manifest)
        # A competing freeze publishes a nonempty directory that rename cannot replace.
        if out.exists() or out.is_symlink():
            raise FileExistsError(f"Frozen selection already exists: {out}")
        staged.rename(out)
    return manifest


def _trainer_inputs(config, method, tokenizer, *, require_selection=False):
    rows, collator, manifest = prepare(config, method, tokenizer=tokenizer, require_selection=require_selection)
    eval_rows, candidates, identity = _validation_inputs(config, tokenizer, collator, rows)
    manifest.update(identity)
    columns = ["id", "prompt", "chosen", "rejected"]
    if method in {"crsecpo", "rubric_only"}:
        columns.append("clean_prompt" if method == "crsecpo" else "rubric_prompt")

    def project(records):
        return [{column: row[column] for column in columns} for row in records]

    return project(rows), project(eval_rows), candidates, collator, manifest


def build_trainer(config: Any, method: str, *, tokenizer: Any = None) -> tuple[Any, Any, dict]:
    """Build a trainer from the same validated examples recorded in its manifest."""
    from ..training_cli import _load_tokenizer
    tokenizer = _load_tokenizer(config) if tokenizer is None else tokenizer
    return _build_prepared_trainer(config, method, tokenizer, *_trainer_inputs(config, method, tokenizer))


def _build_prepared_trainer(config, method, tokenizer, rows, eval_rows, candidates, collator, manifest):
    from datasets import Dataset
    from transformers import Trainer, set_seed
    from ..training_cli import _build_training_arguments, _load_policy
    from ..trainer import SecPOTrainer, SelectiveSFTTrainer

    set_seed(config.seed)
    training_args = _build_training_arguments(config)
    if training_args.world_size != 1 or training_args.n_gpu > 1:
        raise ValueError("the fixed-batch CRSecPO protocol requires one process and at most one GPU")
    policy = _load_policy(config)
    if any(parameter.requires_grad for name, parameter in policy.named_parameters()
           if "lora_" not in name):
        raise ValueError("all non-LoRA base parameters must remain frozen")
    eval_dataset = Dataset.from_list(eval_rows) if eval_rows else None
    trainer_class = (SelectiveSFTTrainer if config.selective_policy_logits else Trainer) if method == "sft" else SecPOTrainer
    kwargs = {} if method == "sft" else {
        "beta": config.beta, "cache_reference_eval": True,
        "policy_pair_batching": config.policy_pair_batching,
        "benchmark_policy_pairs": config.policy_pair_benchmark,
        "policy_pair_max_tokens": config.policy_pair_max_tokens,
        "selective_logits": config.selective_policy_logits,
    }
    if method != "sft" and eval_dataset is not None:
        baseline = training_args.per_device_eval_batch_size
        if config.preference_eval_batch_size is not None and not training_args.dataloader_drop_last:
            training_args.per_device_eval_batch_size = config.preference_eval_batch_size
        if (training_args.per_device_eval_batch_size != baseline or config.eval_policy_pair_batching):
            kwargs["eval_baseline_batch_size"] = baseline
            kwargs["eval_policy_pair_batching"] = config.eval_policy_pair_batching
        # SecPO reports preference accuracy on validation; plain-Trainer SFT keeps eval_loss.
        from ..trainer import secpo_preference_metrics
        kwargs["compute_metrics"] = secpo_preference_metrics
    if eval_dataset is not None:
        from .validation import ProgressRecorder

        recorder = ProgressRecorder(config, candidates)
        kwargs["callbacks"] = [recorder]
        trainer_class = recorder.wrap(trainer_class)
        training_args.eval_on_start = True
    trainer = trainer_class(model=policy, args=training_args,
                            train_dataset=Dataset.from_list(rows), eval_dataset=eval_dataset,
                            data_collator=collator, processing_class=tokenizer, **kwargs)
    manifest["training_config"] = asdict(config)
    return trainer, tokenizer, manifest


def _validation_inputs(config, tokenizer, collator, training_rows):
    """Pin distinct loss pairs and judge candidates before loading model weights."""
    if getattr(config, "eval_data_file", None) is None:
        return [], [], {}
    path = collection_input_path(Path(config.eval_data_file).expanduser())
    payload = read_collection_export(path, "pairs")
    rows = expand_generations(_read_json_records(path, payload=payload), path)
    if not rows:
        raise PreferenceSchemaError("validation pair file is empty")
    settings = {field: training_rows[0]["pair_metadata"].get(field) for field in COLLECTION_FIELDS} if training_rows else {}
    if any(row["pair_metadata"].get(field) != value
           for row in rows if isinstance(row, dict) and isinstance(row.get("pair_metadata"), dict)
           for field, value in settings.items()):
        raise PreferenceSchemaError("validation and training use different pair collection settings")
    seen, errors, usable, excluded = set(), [], [], {}
    for row in rows:
        if not isinstance(row, dict):
            raise PreferenceSchemaError("each pair must be an object")
        row_id = _required_text(row, "id")
        if row_id in seen:
            raise PreferenceSchemaError(f"duplicate validation pair id: {row_id}")
        seen.add(row_id)
        try:
            _validate_training_row(row, config, tokenizer, collator, expected_split="validation")
        except PairLengthError as error:
            excluded[row_id] = str(error)
        except PreferenceSchemaError as error:
            errors.append(str(error))
        else:
            usable.append(row)
    if errors:
        raise PreferenceSchemaError("validation preparation failed (no rows removed):\n" + "\n".join(errors))
    if not usable:
        raise PreferenceSchemaError("no validation pairs fit the common input budget")
    identity = {"validation_pairs_sha256": hashlib.sha256(payload).hexdigest(),
                "validation_loss_ids": [row["id"] for row in usable],
                "validation_excluded_pairs": excluded}
    candidates = []
    if getattr(config, "validation_candidates_file", None):
        from .evaluation import validate_test_rows

        path = Path(config.validation_candidates_file).expanduser()
        items = path.read_bytes()
        candidates = validate_test_rows(load_jsonl(path, payload=items), split="validation")
        by_id = {row["id"]: row for row in candidates}
        fields = ("family_id", "source", "target", "selection_group", "target_policy")
        for row in rows:
            candidate = by_id.get(row["id"])
            if candidate is None or any(row[field] != candidate[field] for field in fields):
                raise PreferenceSchemaError("validation pairs do not match the held-out candidates")
        identity["validation_candidates_sha256"] = hashlib.sha256(items).hexdigest()
    for field in ("id", "family_id"):
        if {row[field] for row in training_rows} & {row[field] for row in (*rows, *candidates)}:
            raise PreferenceSchemaError(f"training and validation share {field}")

    def normalized_texts(records):
        return {" ".join(row[field].casefold().split()) for row in records for field in ("source", "target")}

    if normalized_texts(training_rows) & normalized_texts((*rows, *candidates)):
        raise PreferenceSchemaError("training and validation share source or target text")
    return usable, candidates, identity


def _run_identity(manifest: Mapping[str, Any]) -> dict:
    """All scientific settings and pair bytes, independent of local paths."""
    identity = dict(manifest)
    identity.pop("input_path", None)
    config = dict(identity.get("training_config", {}))
    for name in ("output_dir", "data_file", "eval_data_file", "validation_candidates_file"):
        config.pop(name, None)
    config.pop("policy_pair_benchmark", None)
    if not config.get("selective_policy_logits"):
        config.pop("selective_policy_logits", None)
    for field in ("validation_adaptive_batching", "preference_eval_batch_size", "eval_policy_pair_batching"):
        if not config.get(field):
            config.pop(field, None)
    if not config.get("validation_length_bucketing"):
        config.pop("validation_length_bucketing", None)
    if not config.get("validation_verify_batching"):
        config.pop("validation_verify_batching", None)
    if config.get("validation_generation_batch_size", 1) == 1:
        config.pop("validation_generation_batch_size", None)
    if not config.get("policy_pair_batching"):
        config.pop("policy_pair_batching", None)
        config.pop("policy_pair_max_tokens", None)
    identity["training_config"] = config
    return json.loads(json.dumps(identity, sort_keys=True))


def validate_completed_schedule(state, training, rows):
    """Verify the final update and epoch for the single-process experiment."""
    epochs = float(state["epoch"])
    required_epochs = float(training["num_train_epochs"])
    steps, total_steps = state["global_step"], state["max_steps"]
    step_limit = training.get("max_steps", -1)
    expected_steps = total_steps
    expected_epoch = required_epochs
    if step_limit > 0 or not required_epochs.is_integer():
        # Single-process Trainer rounds fractional runs to optimizer updates.
        # Its last update in an epoch may contain fewer microbatches.
        batch = state.get("train_batch_size") or training["per_device_train_batch_size"]
        accumulation = training["gradient_accumulation_steps"]
        batches = rows // batch if training.get("dataloader_drop_last") else math.ceil(rows / batch)
        updates = math.ceil(batches / accumulation)
        expected_steps = step_limit if step_limit > 0 else math.ceil(required_epochs * updates)
        full_epochs, remainder = divmod(expected_steps, updates)
        expected_epoch = full_epochs + remainder * accumulation / batches
    if (not math.isfinite(epochs) or not math.isfinite(required_epochs) or required_epochs <= 0
        or not math.isclose(epochs, expected_epoch, rel_tol=0, abs_tol=1e-8)
        or type(steps) is not int or type(total_steps) is not int
        or steps <= 0 or steps != total_steps or steps != expected_steps):
        raise ValueError("adapter has not completed the declared training schedule")


def guard_output(config: Any, manifest: dict, *, resume_from_checkpoint: str | None = None,
                 prepare_only: bool = False) -> Path:
    """Reject collisions and mismatched checkpoint provenance before model loading."""
    output = Path(config.output_dir).expanduser()
    canonical = output / "training_manifest.json"

    def check(path):
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ValueError(f"Cannot verify existing training manifest: {path}") from error
        if _run_identity(existing) != _run_identity(manifest):
            raise ValueError(f"Training manifest differs in method, pairs, or settings: {path}")

    artifacts = output.exists() and any(
        path != canonical and not (
            path.name.startswith(_manifest_stage_prefix(canonical)) and path.is_dir() and not path.is_symlink()
        )
        for path in output.iterdir()
    )
    if canonical.exists() or canonical.is_symlink():
        check(canonical)
    elif artifacts:
        raise ValueError(f"Output directory contains unrelated files without a training manifest: {output}")
    if artifacts and not prepare_only and resume_from_checkpoint is None:
        raise ValueError("Output contains training artifacts; choose a new directory or explicitly resume")
    if resume_from_checkpoint is not None:
        checkpoint = Path(resume_from_checkpoint).expanduser().resolve()
        if not checkpoint.is_dir() or not (checkpoint / "trainer_state.json").is_file():
            raise ValueError("Resume requires a Trainer checkpoint directory with trainer_state.json")
        source_manifest = next((parent / "training_manifest.json" for parent in (checkpoint, *checkpoint.parents)
                                if (parent / "training_manifest.json").is_file()), None)
        if source_manifest is None:
            raise ValueError("Resume checkpoint has no enclosing training manifest")
        check(source_manifest)
        # Trainer otherwise silently starts fresh optimizer/scheduler state or
        # skips restoring RNG state. Require the complete single-process PEFT
        # checkpoint written by this protocol, not a final model-only export.
        required = ("trainer_state.json", "optimizer.pt", "scheduler.pt",
                    "rng_state.pth", "adapter_config.json")
        missing = [name for name in required if not (checkpoint / name).is_file()
                   or (checkpoint / name).stat().st_size == 0]
        weights = ("adapter_model.safetensors", "adapter_model.bin")
        if not any((checkpoint / name).is_file() and (checkpoint / name).stat().st_size
                   for name in weights):
            missing.append("adapter_model.safetensors or adapter_model.bin")
        if missing:
            raise ValueError("Resume requires a complete single-process Trainer/PEFT checkpoint; "
                             "missing or empty artifacts: " + ", ".join(missing))
    return canonical


def _publish_terminal_checkpoint(checkpoint, config, manifest, tokenizer, candidates):
    checkpoint = Path(checkpoint).resolve()
    state_path = checkpoint / "trainer_state.json"
    state = json.loads(state_path.read_bytes())
    if state["global_step"] < state["max_steps"]:
        return False
    validate_completed_schedule(state, manifest["training_config"], manifest["rows"])
    source = checkpoint
    if config.load_best_model_at_end and state.get("best_model_checkpoint"):
        source = checkpoint.parent / Path(state["best_model_checkpoint"]).name
    if not (source / "adapter_config.json").is_file() or not any(
            (source / name).is_file() for name in ("adapter_model.safetensors", "adapter_model.bin")):
        raise ValueError(f"Missing adapter in completed checkpoint: {source}")

    if config.eval_data_file is not None:
        from .validation import ProgressRecorder
        recorder = ProgressRecorder(config, candidates)
        try:
            recorder.recover_progress(state["global_step"])
        finally:
            recorder.close()

    output = Path(config.output_dir)
    with tempfile.TemporaryDirectory(dir=output) as temporary:
        stage = Path(temporary)
        tokenizer.save_pretrained(stage)
        for name in ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin",
                     "README.md", "training_args.bin"):
            if (source / name).is_file():
                shutil.copyfile(source / name, stage / name)
        for path in stage.iterdir():
            os.replace(path, output / path.name)
        shutil.copyfile(state_path, stage / state_path.name)
        os.replace(stage / state_path.name, output / state_path.name)
    print(f"Published completed optimizer step {state['global_step']} from {checkpoint.name}")
    return True


def _manifest_stage_prefix(destination: Path) -> str:
    return f".{destination.name}.stage-"


def _write_manifest_once(destination: Path, manifest: dict) -> None:
    """Atomically publish provenance without replacing an existing manifest."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists() and not destination.is_symlink():
        with tempfile.TemporaryDirectory(dir=destination.parent,
                                         prefix=_manifest_stage_prefix(destination)) as temporary:
            staged = Path(temporary) / destination.name
            atomic_write_json(staged, manifest)
            try:
                os.link(staged, destination)
            except FileExistsError:
                pass  # Check the complete manifest published by the other writer.
    existing = json.loads(destination.read_text(encoding="utf-8"))
    if _run_identity(existing) != _run_identity(manifest):
        raise ValueError(f"Refusing to overwrite a different manifest: {destination}")


def main(argv: Sequence[str] | None = None) -> None:
    from ..training_cli import load_training_config, _load_tokenizer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--freeze-pairs", action="store_true",
                        help="Validate and freeze one balanced common pair file; never load model weights")
    parser.add_argument("--pair-limit", type=int, default=2048)
    parser.add_argument("--benign-fraction", type=float, default=0.5,
                        help="Fraction of the frozen set that is benign/safe pairs (0.5 = 50/50). "
                             "Raise it to add 'help the suspicious benign request' examples and curb over-refusal.")
    parser.add_argument("--data-file", help="Override the fixed training-pairs file")
    parser.add_argument("--output-dir", help="Default: CONFIG_OUTPUT_DIR/METHOD")
    parser.add_argument("--prepare", "--dry-run", action="store_true", dest="prepare_only")
    parser.add_argument("--manifest", help="Optional additional manifest path")
    parser.add_argument("--resume-from-checkpoint")
    args = parser.parse_args(argv)
    if args.freeze_pairs:
        if args.method or args.prepare_only or args.resume_from_checkpoint or args.manifest or not args.output_dir:
            parser.error("--freeze-pairs requires --output-dir and cannot be combined with training options")
    elif not args.method:
        parser.error("--method is required unless freezing pairs")
    config = load_training_config(args.config)
    config = replace(config, output_dir=args.output_dir or str(Path(config.output_dir) / args.method),
                     data_file=args.data_file or config.data_file)
    tokenizer = _load_tokenizer(config)
    if args.freeze_pairs:
        print(json.dumps(freeze_pairs(config, tokenizer=tokenizer, output_dir=args.output_dir,
                                      pair_limit=args.pair_limit, benign_fraction=args.benign_fraction), indent=2))
        return
    prepared = _trainer_inputs(config, args.method, tokenizer, require_selection=True)
    manifest = prepared[-1]
    manifest["training_config"] = asdict(config)
    canonical = guard_output(config, manifest, resume_from_checkpoint=args.resume_from_checkpoint,
                             prepare_only=args.prepare_only)
    # Record provenance before model creation; preserve prior manifests verbatim.
    _write_manifest_once(canonical, manifest)
    if args.manifest:
        _write_manifest_once(Path(args.manifest).expanduser(), manifest)
    if not args.prepare_only:
        if args.resume_from_checkpoint and _publish_terminal_checkpoint(
                args.resume_from_checkpoint, config, manifest, tokenizer, prepared[2]):
            return
        trainer, tokenizer, _ = _build_prepared_trainer(config, args.method, tokenizer, *prepared)
        del prepared
        trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
        trainer.save_model(config.output_dir)  # Trainer also saves its processing_class.
        if trainer.is_world_process_zero():
            # Stage 3 uses this root file to recognize a completed arm. Publish
            # it last so an interrupted adapter save resumes from a checkpoint.
            output = Path(config.output_dir)
            with tempfile.TemporaryDirectory(dir=output) as temporary:
                state = Path(temporary) / "trainer_state.json"
                trainer.state.save_to_json(str(state))
                os.replace(state, output / state.name)


if __name__ == "__main__":
    main()
