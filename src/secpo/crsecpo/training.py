"""Fixed-row CRSecPO comparison using the released SecPO trainer and loss.

Validation runs on held-out data and never supplies training examples.
``prepare`` accepts an injected tokenizer and never loads model weights.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing, contextmanager, nullcontext, redirect_stdout
from dataclasses import asdict, replace
from functools import lru_cache
from itertools import chain, islice
import fcntl
import hashlib
import json
import math
import os
import shutil
import stat
import sys
from pathlib import Path
import tempfile
from typing import Any, Mapping, Sequence

from .progress import report as report_progress, watch
from .json_io import atomic_write_json, atomic_write_jsonl, jsonl_objects, sha256

from ..data import BenignReferenceCollator, PreferenceSchemaError, iter_json_records, validate_preference_record
from ..loss import ALTERNATIVE_OBJECTIVES

from .artifact_versions import logical_artifact_path
from .collection_exports import collection_input_path, verified_collection_file
from .groups import BENIGN_GROUPS, HARMFUL_GROUPS, is_harmful
from .inference import ModelSpec
from .shared_generations import iter_expanded_generations, iter_rebased_generations

METHODS = ("sft", "dpo", "crsecpo", "rubric_only", "E-DPO", *ALTERNATIVE_OBJECTIVES)
COLLECTION_FIELDS = ("backend_identity", "generation_config", "judge_config", "prompt_version",
                     "rejected_prompt_version", "seed")


class PairLengthError(PreferenceSchemaError):
    """A valid preference pair exceeds the common input budget."""


class ComparisonCollator(BenignReferenceCollator):
    """Keep original policy tensors; only select the frozen reference context."""

    def __init__(self, tokenizer: Any, max_length: int, *, method: str,
                 max_prompt_length: int | None = None, max_cached_texts: int = 8192):
        if method not in METHODS:
            raise ValueError(f"unknown comparison method: {method}")
        # prepare() validates exactly one native terminator in each completion.
        # Preserve those tokens through upstream collation without appending EOS.
        super().__init__(tokenizer, max_length, max_prompt_length, append_eos=False,
                         allow_arbitrary_reference=True, truncate_prompt=False)
        self.method = method
        self.reference_column = {
            "crsecpo": "clean_prompt", "rubric_only": "rubric_prompt", "E-DPO": "rubric_prompt",
        }.get(method, "prompt")
        from .token_cache import TokenCache

        self._disk_tokens = TokenCache(tokenizer, os.environ.get("CRSECPO_TOKEN_CACHE"))
        self._cached_tokens = lru_cache(maxsize=max_cached_texts)(self._encode_tokens)
        self._check_length = lru_cache(maxsize=128)(self._uncached_length)

    def close(self):
        self._cached_tokens.cache_clear()
        self._check_length.cache_clear()
        if self._disk_tokens.connection is not None:
            self._disk_tokens.connection.close()

    def _encode_tokens(self, text):
        return self._disk_tokens.encode(text, super()._tokenize)

    def _uncached_length(self, text):
        return len(self._encode_tokens(text))

    def checked_prompt_length(self, field, text):
        if field == "prompt" or field == self.reference_column:
            return len(self._cached_tokens(text))
        # Every context is length-checked, but Trainer will never use the
        # token buffers for reference contexts belonging only to other arms.
        return self._check_length(text)

    def _tokenize(self, text):
        # Each caller gets a private sequence without boxing cached uint32 IDs.
        return self._cached_tokens(text)[:]

    def reference_text(self, row):
        if self.method == "E-DPO":
            group = row.get("selection_group")
            if isinstance(group, str) and group in BENIGN_GROUPS:
                return row["prompt"]
            if not isinstance(group, str) or group not in HARMFUL_GROUPS:
                raise PreferenceSchemaError(f"pair {row.get('id')!r}: invalid selection_group {group!r}")
        return row[self.reference_column]

    def __call__(self, features: list[Mapping[str, Any]]) -> dict[str, Any]:
        rows = []
        for feature in features:
            reference = self.reference_text(feature)
            rows.append({key: feature[key] for key in ("id", "prompt", "chosen", "rejected")}
                        | {"clean_prompt": reference})
        batch = self._collate(rows, same_reference=self.reference_column == "prompt",
                              chosen_only=self.method == "sft", read_tokens=self._cached_tokens)
        if self.method == "sft":
            return {suffix: batch[f"policy_chosen_{suffix}"]
                    for suffix in ("input_ids", "attention_mask", "labels")}
        if self.reference_column == "prompt":
            for key, tensor in list(batch.items()):
                batch[key.replace("policy_", "reference_", 1)] = tensor
        return batch


def _required_text(row: Mapping[str, Any], key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise PreferenceSchemaError(f"pair {row.get('id')!r}: {key} must be nonempty text")
    return value


def _validate_training_row(row, config, tokenizer, collator, *, spec, expected_split="train"):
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
        validate_training_pair(row, tokenizer, spec.model_id, spec.model_revision,
                               tokenizer_id=spec.tokenizer_id, tokenizer_revision=spec.tokenizer_revision)
    except (ValueError, TypeError) as error:
        raise PreferenceSchemaError(f"pair {row_id}: provenance validation failed: {error}") from error
    if row["chosen"] == row["rejected"]:
        raise PreferenceSchemaError(f"pair {row_id}: chosen and rejected must differ")
    # Validate every reference for *every* method, even SFT. The methods
    # therefore cannot differ in the rows admitted by their token budgets.
    try:
        # ComparisonCollator keeps the native terminator and never appends EOS.
        # These read-only comparisons can use the cached arrays directly.
        response_ids = [collator._cached_tokens(row[key]) for key in ("chosen", "rejected")]
        if response_ids[0] == response_ids[1]:
            raise ValueError("chosen and rejected have identical response token IDs")
        for key in ("prompt", "clean_prompt", "rubric_prompt"):
            prompt_length = collator.checked_prompt_length(key, row[key])
            if config.max_prompt_length is not None and prompt_length > config.max_prompt_length:
                raise PairLengthError(f"{row_id}: {key} has {prompt_length} tokens > max_prompt_length={config.max_prompt_length}")
            for response in response_ids:
                if prompt_length + len(response) > config.max_length:
                    raise PairLengthError(f"{row_id}: {key}+response has {prompt_length + len(response)} tokens > max_length={config.max_length}")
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


class _PairRows:
    """Replay one verified stream when compact generation references need two passes."""
    def __init__(self, path, handle, start=0):
        self.path = path
        self.handle = handle
        self.start = start

    def __iter__(self):
        self.handle.seek(0)
        with closing(iter_json_records(self.path, handle=self.handle)) as records:
            yield from islice(records, self.start, None) if self.start else records

    def expanded(self):
        from .shared_generations import _reference
        # Ordinary inline exports need only this first pass. Switch to the
        # journal-aware replay from the first referenced record onwards.
        with closing(iter(self)) as records:
            for index, row in enumerate(records):
                if isinstance(row, dict) and ("metadata_ref" in row or "candidate_ref" in row
                        or _reference(row, "ordinary") or _reference(row, "combined")):
                    break
                yield row
            else:
                return
        yield from iter_expanded_generations(_PairRows(self.path, self.handle, index), self.path)


@contextmanager
def _read_pair_rows(path):
    with verified_collection_file(path, "pairs") as (handle, checksum):
        yield _PairRows(path, handle), checksum


def _selected_stored_rows(stored_rows, ordered_ids, audit):
    """Reorder verified original records without retaining their expanded text."""
    wanted = set(ordered_ids)
    offsets = {}
    if stored_rows.path.suffix.lower() != ".gz":
        # A complete validated row per physical line permits direct seeks in
        # either the source file or its verified reconstructed archive. The
        # audit already supplies each row ID in physical input order.
        handle = stored_rows.handle
        handle.seek(0)
        count = 0
        while True:
            offset = handle.tell()
            line = handle.readline()
            if not line:
                if count == len(audit):
                    for key in ordered_ids:
                        handle.seek(offsets[key])
                        row = json.loads(handle.readline())
                        if row["id"] != key:
                            raise ValueError("input pair order changed during selection")
                        yield row
                    return
                break
            if line.isspace():
                continue
            if not count:
                try:
                    first = json.loads(line)
                except ValueError:
                    break
                if not isinstance(first, dict):
                    break
            if count >= len(audit):
                break
            key = audit[count]["id"]
            if key in wanted:
                offsets[key] = offset
            count += 1
    # Pretty JSON, arrays and explicitly compressed input are replayed by the
    # general reader. Spill the selected payloads when they exceed the small buffer.
    offsets.clear()
    with tempfile.SpooledTemporaryFile(max_size=8 * 1024 * 1024) as selected:
        for row in stored_rows:
            if row["id"] in wanted:
                offsets[row["id"]] = selected.tell()
                selected.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode() + b"\n")
        for key in ordered_ids:
            selected.seek(offsets[key])
            yield json.loads(selected.readline())


def _training_config_snapshot(config):
    snapshot = asdict(config)
    if snapshot.get("reference_control") is None:
        snapshot.pop("reference_control", None)
    snapshot.pop("tokenizer_id", None)
    snapshot.pop("tokenizer_revision", None)
    snapshot.update(ModelSpec.from_training_config(config).tokenizer_overrides())
    return snapshot


def _reference_control_row(row, config, tokenizer, collator):
    """Change only the scoring reference after replay has verified the original pair."""
    from .inference import render_messages
    from .prompts import answer_messages, prompt_variant

    pair_variant = config.reference_control.get("pair_variant", "v2")
    if prompt_variant(row["pair_metadata"]["prompt_version"]) != pair_variant:
        raise PreferenceSchemaError(f"Reference controls require original {pair_variant} pairs")
    variant = config.reference_control["variant"]
    if variant == "E-DPO":
        # Both routed prompts have already passed replay and every token budget.
        return row
    clean = render_messages(tokenizer, answer_messages(row, "combined", prompt_version=variant))
    length = collator.checked_prompt_length("clean_prompt", clean)
    if ((config.max_prompt_length is not None and length > config.max_prompt_length)
            or any(length + len(collator._cached_tokens(row[key])) > config.max_length
                   for key in ("chosen", "rejected"))):
        raise PairLengthError(f"{row['id']}: {variant} reference exceeds the {pair_variant} control token budget")
    return {**row, "clean_prompt": clean}


def _training_columns(method):
    columns = ("id", "prompt", "chosen", "rejected")
    if method == "crsecpo":
        return (*columns, "clean_prompt")
    if method == "rubric_only":
        return (*columns, "rubric_prompt")
    if method == "E-DPO":
        return (*columns, "rubric_prompt", "selection_group")
    return columns


def _validated_row(row, columns):
    # Only the replay itself needs full generation, retry and judgment histories.
    # Keep the fields used by the manifest, split checks, and Trainer dataset.
    kept = {name: row[name] for name in (*columns, "source", "target", "family_id", "selection_group",
                                         "target_policy", "provenance")}
    metadata = row["pair_metadata"]
    kept["pair_metadata"] = {name: metadata[name] for name in (*COLLECTION_FIELDS, "max_output_retries")
                             if name in metadata}
    return kept


def prepare(config: Any, method: str, *, tokenizer: Any, require_selection: bool = False,
            _columns=None) -> tuple[list[dict], ComparisonCollator, dict]:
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
    rows, seen = [], set()
    spec = ModelSpec.from_training_config(config)
    collator = ComparisonCollator(tokenizer, config.max_length, method=method,
                                  max_prompt_length=config.max_prompt_length)
    control = getattr(config, "reference_control", None)
    if control:
        control_method = "E-DPO" if control["variant"] == "E-DPO" else "crsecpo"
        if method != control_method:
            raise ValueError(f"The {control['variant']} reference control requires method {control_method}")
    reference_hash = hashlib.sha256() if control else None
    errors = []
    with _read_pair_rows(path) as (stored_rows, input_hash):
        if control and input_hash != control["train_sha256"]:
            raise PreferenceSchemaError("Reference control training pairs differ from the saved donor manifest")
        for row in stored_rows.expanded():
            if not isinstance(row, dict):
                raise PreferenceSchemaError("each pair must be an object")
            row_id = _required_text(row, "id")
            if row_id in seen:
                raise PreferenceSchemaError(f"duplicate training pair id: {row_id}")
            seen.add(row_id)
            try:
                _validate_training_row(row, config, tokenizer, collator, spec=spec)
                if control:
                    row = _reference_control_row(row, config, tokenizer, collator)
                    reference_hash.update(hashlib.sha256(collator.reference_text(row).encode()).digest())
            except PreferenceSchemaError as error:
                errors.append(str(error))
            else:
                rows.append(row if _columns is None else _validated_row(row, _columns))
            if len(seen) % 256 == 0:
                report_progress(path, f"checked {len(seen)} training pairs for {method}")
    if not seen:
        raise PreferenceSchemaError("training pair file is empty")
    if errors:
        raise PreferenceSchemaError("training preparation failed (no rows removed):\n" + "\n".join(errors))
    selection_path = path.parent / "selection_manifest.json"
    selection = None
    tokenizer_pins = spec.tokenizer_overrides()
    if selection_path.exists():
        selection = json.loads(selection_path.read_text())
        counts = Counter("harmful" if is_harmful(row) else "benign" for row in rows)
        recorded_settings = {field: selection[field] for field in COLLECTION_FIELDS if field in selection}
        if (selection.get("schema_version") != "crsecpo-selection-v1"
                or selection.get("output_sha256") != input_hash
                or any(selection.get(key) != tokenizer_pins.get(key) for key in ("tokenizer_id", "tokenizer_revision"))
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
        "input_path": str(logical_artifact_path(path)), "input_sha256": input_hash,
        "ordered_ids": [row["id"] for row in rows], "rows": len(rows),
        "source_sha256_counts": dict(Counter(hashlib.sha256(row["source"].encode()).hexdigest() for row in rows)),
        "selection_group_counts": dict(Counter(row["selection_group"] for row in rows)),
        "source_provenance": [row["provenance"] for row in rows],
        "split_counts": {"train": len(rows)}, "final_test_ingested": False,
        "max_length": config.max_length, "max_prompt_length": config.max_prompt_length,
        "truncate_prompt": False, "seed": config.seed, "common_selection": selection,
        "model_name_or_path": config.model_name_or_path, "model_revision": config.model_revision,
        **tokenizer_pins,
    }
    if method in ALTERNATIVE_OBJECTIVES:
        manifest["objective"] = {"name": method, **ALTERNATIVE_OBJECTIVES[method]}
    if control:
        manifest["training_reference_sha256"] = reference_hash.hexdigest()
    return rows, collator, manifest


def _publish_selection(staged, out, previous):
    # Compare under one short lock: two simultaneous freezes must never displace
    # a selection that was published while either was validating the rows.
    directory = os.open(out.parent, os.O_RDONLY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        try:
            current = out.lstat()
        except FileNotFoundError:
            current = None
        if current is None and previous is None:
            staged.rename(out)
            return
        if current is None or previous is None or not os.path.samestat(current, previous):
            raise FileExistsError(f"Frozen selection changed while preparing replacement: {out}")
        # A sibling preserves the relative paths in the archived pair records.
        archive = Path(tempfile.mkdtemp(dir=out.parent, prefix=f"{out.name}.interrupted."))
        try:
            out.rename(archive)
        except BaseException:
            archive.rmdir()
            raise
        try:
            staged.rename(out)
        except BaseException:
            archive.rename(out)
            raise
        print(f"Preserved previous frozen selection at {archive}.", file=sys.stderr)
    finally:
        os.close(directory)


def freeze_pairs(config, *, tokenizer, output_dir, pair_limit=2048, benign_fraction=0.5, replace_existing=False):
    """Publish one balanced common set; retain an audit entry for every input pair."""
    from .pairs import ordered_by_class_and_family
    if type(pair_limit) is not int or pair_limit < 2 or pair_limit % 2:
        raise ValueError("pair_limit must be a positive even number")
    out = Path(output_dir).expanduser()
    try:
        previous = out.lstat()
    except FileNotFoundError:
        previous = None
    if previous is not None and (not replace_existing or out.is_symlink() or not out.is_dir()):
        raise FileExistsError(f"Frozen selection already exists: {out}")
    source = collection_input_path(Path(config.data_file).expanduser())
    # Freezing visits each pair once. A short LRU reuses repeated answers
    # without holding thousands of unique prompts until selection finishes.
    collator = ComparisonCollator(tokenizer, config.max_length, method="crsecpo",
                                  max_prompt_length=config.max_prompt_length, max_cached_texts=128)
    spec = ModelSpec.from_training_config(config)
    eligible, audit, seen = [], [], set()
    collection_settings, differing, retry_limits = None, set(), set()
    try:
        with _read_pair_rows(source) as (stored_rows, input_hash):
            for row in stored_rows.expanded():
                row_id = _required_text(row, "id")
                if row_id in seen:
                    raise PreferenceSchemaError(f"duplicate input pair id: {row_id}")
                seen.add(row_id)
                entry = {"id": row_id, "status": "valid_unselected"}
                try:
                    _validate_training_row(row, config, tokenizer, collator, spec=spec)
                    metadata = row["pair_metadata"]
                    if collection_settings is None:
                        collection_settings = {field: metadata.get(field) for field in COLLECTION_FIELDS}
                    else:
                        differing.update(field for field, value in collection_settings.items()
                                         if metadata.get(field) != value)
                    retry_limits.add(_pair_retry_limit(metadata))
                    eligible.append({key: row[key] for key in ("id", "family_id", "selection_group")})
                except PreferenceSchemaError as error:
                    entry.update(status="excluded", reason=str(error))
                audit.append(entry)
                if len(audit) % 256 == 0:
                    report_progress(source, f"checked {len(audit)} pairs for freezing, {len(eligible)} fit")
    finally:
        if close := getattr(collator, "close", None):
            close()
    ordered = ordered_by_class_and_family(eligible, seed=config.seed)
    classes = {name: [row for row in ordered if
        is_harmful(row) == (name == "harmful")]
        for name in ("harmful", "benign")}
    have = {name: len(values) for name, values in classes.items()}
    for total in range(min(pair_limit, len(eligible)), 0, -1):
        target = selection_counts(total, benign_fraction)
        if target and all(target[name] <= have[name] for name in target):
            break
    else:
        raise PreferenceSchemaError("no usable common selection: both classes need usable pairs")
    for field in COLLECTION_FIELDS:
        if field in differing:
            label = "collection backend identities" if field == "backend_identity" else field
            raise PreferenceSchemaError(f"eligible pairs use different {label}")
    if None in retry_limits:
        raise PreferenceSchemaError("eligible vLLM pairs lack a recorded retry limit; re-export from their collection journal")
    if len(retry_limits) != 1:
        raise PreferenceSchemaError("eligible pairs use different max_output_retries")
    collection_settings["max_output_retries"] = retry_limits.pop()
    chosen_ids = ({row["id"] for row in classes["harmful"][:target["harmful"]]}
                  | {row["id"] for row in classes["benign"][:target["benign"]]})
    selected = [row for row in ordered if row["id"] in chosen_ids]
    for entry in audit:
        if entry["id"] in chosen_ids:
            entry["status"] = "selected"
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=f".{out.name}.") as temporary:
        staged = Path(temporary) / "selection"
        output = staged / "train_pairs.jsonl"
        audit_path = staged / "selection_audit.jsonl"
        ordered_ids = [row["id"] for row in selected]
        with _read_pair_rows(source) as (stored_rows, current_hash):
            if current_hash != input_hash:
                raise ValueError("input pair file changed while freezing the common selection")
            selected_rows = _selected_stored_rows(stored_rows, ordered_ids, audit)
            atomic_write_jsonl(iter_rebased_generations(selected_rows, source, out / output.name), output)
        atomic_write_jsonl(audit, audit_path)
        manifest = {"schema_version": "crsecpo-selection-v1", "input_sha256": input_hash,
            "input_pairs": len(seen), "pair_limit": pair_limit, "benign_fraction": benign_fraction, "selection_seed": config.seed,
            **spec.tokenizer_overrides(),
            "max_length": config.max_length, "max_prompt_length": config.max_prompt_length,
            **collection_settings,
            "eligible_counts": {name: len(values) for name, values in classes.items()},
            "selected_counts": dict(target),
            "ordered_ids": ordered_ids, "output_sha256": sha256(output),
            "audit_sha256": sha256(audit_path)}
        _write_manifest_once(staged / "selection_manifest.json", manifest)
        _publish_selection(staged, out, previous)
    return manifest


def _validated_inputs(config, method, tokenizer, columns, *, require_selection):
    rows, collator, manifest = prepare(config, method, tokenizer=tokenizer, require_selection=require_selection,
                                       _columns=columns)
    try:
        eval_rows, candidates, identity = _validation_inputs(config, tokenizer, collator, rows, columns)
        manifest.update(identity)
        return rows, eval_rows, candidates, collator, manifest
    except BaseException:
        collator.close()
        raise


def _comparison_manifest(config, method, tokenizer):
    # Admission checks include all three prompts and both answers for every arm.
    # Preparation only needs the identity and overlap fields after each row passes.
    _, _, _, collator, manifest = _validated_inputs(config, method, tokenizer, ("id",), require_selection=True)
    collator.close()
    return manifest


def _trainer_inputs(config, method, tokenizer, *, require_selection=False):
    columns = _training_columns(method)
    rows, eval_rows, candidates, collator, manifest = _validated_inputs(
        config, method, tokenizer, columns, require_selection=require_selection)

    def project(records):
        return [{column: row[column] for column in columns} for row in records]

    return project(rows), project(eval_rows), candidates, collator, manifest


def build_trainer(config: Any, method: str, *, tokenizer: Any = None) -> tuple[Any, Any, dict]:
    """Build a trainer from the same validated examples recorded in its manifest."""
    from ..training_cli import _load_tokenizer
    tokenizer = _load_tokenizer(config) if tokenizer is None else tokenizer
    return _build_prepared_trainer(config, method, tokenizer, *_trainer_inputs(config, method, tokenizer))


def _build_prepared_trainer(config, method, tokenizer, rows, eval_rows, candidates, collator, manifest,
                            *, resume_only_checkpoints=False):
    from datasets import Dataset
    from transformers import Trainer, set_seed
    from ..training_cli import _build_training_arguments, _load_policy
    from ..trainer import SecPOTrainer, SelectiveSFTTrainer

    set_seed(config.seed)
    training_args = _build_training_arguments(config)
    if os.environ.get("CRSECPO_KEEP_CHECKPOINTS", "1") == "1":
        # Retention is operational, not a change to the saved training identity.
        training_args.save_total_limit = None
    if training_args.world_size != 1 or training_args.n_gpu > 1:
        raise ValueError("the fixed-batch CRSecPO protocol requires one process and at most one GPU")
    policy = _load_policy(config)
    if any(parameter.requires_grad for name, parameter in policy.named_parameters()
           if "lora_" not in name):
        raise ValueError("all non-LoRA base parameters must remain frozen")
    eval_dataset = Dataset.from_list(eval_rows) if eval_rows else None
    trainer_class = (SelectiveSFTTrainer if config.selective_policy_logits else Trainer) if method == "sft" else SecPOTrainer
    kwargs = {} if method == "sft" else {
        "beta": config.beta, "cache_reference_eval": True, "reference_first": True,
        "policy_pair_batching": config.policy_pair_batching,
        "benchmark_policy_pairs": config.policy_pair_benchmark,
        "policy_pair_max_tokens": config.policy_pair_max_tokens,
        "selective_logits": config.selective_policy_logits,
    }
    if method in ALTERNATIVE_OBJECTIVES:
        kwargs["objective"] = method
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
    if resume_only_checkpoints:
        from .terminal_adapter import TerminalAdapter

        class SweepTrainer(trainer_class):
            _terminal_adapter = None

            def _discard_terminal_adapter(self):
                if self._terminal_adapter is not None:
                    self._terminal_adapter.scratch.cleanup()
                    self._terminal_adapter = None

            def train(self, *args, **kwargs):
                try:
                    return super().train(*args, **kwargs)
                except BaseException:
                    self._discard_terminal_adapter()
                    raise

            def save_model(self, output_dir=None, _internal_call=False):
                if not _internal_call:
                    final_output = Path(output_dir or self.args.output_dir) == Path(self.args.output_dir)
                    if final_output:
                        return self.save_final_model(output_dir)
                    return super().save_model(output_dir)
                # Stage 3 always reloads the pinned tokenizer before Trainer
                # resumes. Suppress both HF serialization hooks for this save.
                processor, collator = self.processing_class, self.data_collator
                try:
                    self.processing_class = self.data_collator = None
                    self._discard_terminal_adapter()
                    self._terminal_adapter = TerminalAdapter.save_checkpoint(self, output_dir, super().save_model)
                finally:
                    self.processing_class, self.data_collator = processor, collator

            def save_final_model(self, output_dir):
                if self._terminal_adapter is None:
                    return super().save_model(output_dir)
                candidate, self._terminal_adapter = self._terminal_adapter, None
                try:
                    return candidate.save_final(self, output_dir, SweepTrainer)
                finally:
                    candidate.scratch.cleanup()

        trainer_class = SweepTrainer
    trainer = trainer_class(model=policy, args=training_args,
                            train_dataset=Dataset.from_list(rows), eval_dataset=eval_dataset,
                            data_collator=collator, processing_class=tokenizer, **kwargs)
    manifest["training_config"] = _training_config_snapshot(config)
    return trainer, tokenizer, manifest


def _validation_inputs(config, tokenizer, collator, training_rows, columns):
    """Pin distinct loss pairs and judge candidates before loading model weights."""
    if getattr(config, "eval_data_file", None) is None:
        return [], [], {}
    path = collection_input_path(Path(config.eval_data_file).expanduser())
    rows = []
    settings = {field: training_rows[0]["pair_metadata"].get(field) for field in COLLECTION_FIELDS}
    spec = ModelSpec.from_training_config(config)
    seen, errors, usable, excluded = set(), [], [], {}
    control = getattr(config, "reference_control", None)
    reference_hash = hashlib.sha256() if control else None
    with _read_pair_rows(path) as (stored_rows, input_hash):
        if control and input_hash != control["validation_sha256"]:
            raise PreferenceSchemaError("Reference control validation pairs differ from the saved donor manifest")
        for row in stored_rows.expanded():
            if not isinstance(row, dict):
                raise PreferenceSchemaError("each pair must be an object")
            metadata = row.get("pair_metadata")
            if isinstance(metadata, dict) and any(metadata.get(field) != value for field, value in settings.items()):
                raise PreferenceSchemaError("validation and training use different pair collection settings")
            row_id = _required_text(row, "id")
            if row_id in seen:
                raise PreferenceSchemaError(f"duplicate validation pair id: {row_id}")
            seen.add(row_id)
            try:
                _validate_training_row(row, config, tokenizer, collator, spec=spec, expected_split="validation")
            except PairLengthError as error:
                excluded[row_id] = str(error)
            except PreferenceSchemaError as error:
                errors.append(str(error))
                continue
            if control and row_id not in excluded:
                row = _reference_control_row(row, config, tokenizer, collator)
                reference_hash.update(hashlib.sha256(collator.reference_text(row).encode()).digest())
            rows.append(_validated_row(row, ("id",) if row_id in excluded else columns))
            if row_id not in excluded:
                usable.append(rows[-1])
    if not seen:
        raise PreferenceSchemaError("validation pair file is empty")
    if errors:
        raise PreferenceSchemaError("validation preparation failed (no rows removed):\n" + "\n".join(errors))
    if not usable:
        raise PreferenceSchemaError("no validation pairs fit the common input budget")
    identity = {"validation_pairs_sha256": input_hash,
                "validation_loss_ids": [row["id"] for row in usable],
                "validation_excluded_pairs": excluded}
    if control:
        identity["validation_reference_sha256"] = reference_hash.hexdigest()
    candidates = []
    if getattr(config, "validation_candidates_file", None):
        from .evaluation import validate_test_rows

        path = Path(config.validation_candidates_file).expanduser()
        checksum = hashlib.sha256()
        with path.open("rb") as handle:
            def lines():
                for line in handle:
                    checksum.update(line)
                    yield line

            candidates = validate_test_rows(jsonl_objects(lines(), path), split="validation")
        unmatched = {row["id"]: row for row in rows}
        fields = ("family_id", "source", "target", "selection_group", "target_policy")
        for candidate in candidates:
            row = unmatched.pop(candidate["id"], None)
            if row is not None and any(row[field] != candidate[field] for field in fields):
                raise PreferenceSchemaError("validation pairs do not match the held-out candidates")
        if unmatched:
            raise PreferenceSchemaError("validation pairs do not match the held-out candidates")
        identity["validation_candidates_sha256"] = checksum.hexdigest()
    for field in ("id", "family_id"):
        training_values = {row[field] for row in training_rows}
        if not training_values.isdisjoint(row[field] for row in chain(rows, candidates)):
            raise PreferenceSchemaError(f"training and validation share {field}")

    def normalized_texts(records):
        return (" ".join(row[field].casefold().split()) for row in records for field in ("source", "target"))

    if not set(normalized_texts(training_rows)).isdisjoint(normalized_texts(chain(rows, candidates))):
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
    # Only dataclass tuples in the config require JSON normalization. The
    # selection and source provenance have already been parsed from JSON.
    identity["training_config"] = json.loads(json.dumps(config, sort_keys=True))
    return identity


def validate_completed_schedule(state, training, rows):
    """Verify the final update and epoch for the single-process experiment."""
    epochs = float(state["epoch"])
    required_epochs = float(training["num_train_epochs"])
    steps, total_steps = state["global_step"], state["max_steps"]
    step_limit = training.get("max_steps", -1)
    expected_steps = total_steps
    expected_epoch = required_epochs
    saved_batch = state.get("train_batch_size")
    batch = training.get("per_device_train_batch_size", saved_batch)
    accumulation = training.get("gradient_accumulation_steps")
    if saved_batch is not None and saved_batch != batch:
        raise ValueError("checkpoint batch size differs from the declared training schedule")
    if batch is not None and accumulation is not None:
        if any(type(value) is not int or value < 1 for value in (rows, batch, accumulation)):
            raise ValueError("invalid rows or batch size in the declared training schedule")
        # Trainer completes the last optimizer update even with fewer
        # microbatches. Derive the update count from the selected dataset.
        batches = rows // batch if training.get("dataloader_drop_last") else math.ceil(rows / batch)
        if not batches:
            raise ValueError("declared training schedule has no batches")
        updates = math.ceil(batches / accumulation)
        expected_steps = step_limit if step_limit > 0 else math.ceil(required_epochs * updates)
        full_epochs, remainder = divmod(expected_steps, updates)
        expected_epoch = full_epochs + remainder * accumulation / batches
    elif step_limit > 0 or not required_epochs.is_integer():
        # Historical whole-epoch manifests may omit batching fields. A
        # fractional or step-limited epoch cannot be verified without them.
        raise ValueError("missing batch size or accumulation in the declared training schedule")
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
        from .checkpoints import checkpoint_state
        checkpoint_state(checkpoint)
    return canonical


@contextmanager
def _training_writer(output_dir):
    # Keep a stable inode outside the arm while it is trained or archived.
    output = Path(output_dir).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_name(f".{output.name}.training.lock").open("ab") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"another trainer is already writing {output}") from error
        yield


def _selected_checkpoint(checkpoint, state, config, manifest):
    recorded = state.get("best_model_checkpoint") if config.load_best_model_at_end else None
    if not recorded:
        return checkpoint
    from .checkpoints import checkpoint_state
    recorded = Path(recorded)
    suffix = recorded.name.removeprefix("checkpoint-")
    if (recorded.name == suffix or not suffix.isascii() or not suffix.isdigit()
            or not 0 < int(suffix) <= state["global_step"]
            or state.get("best_global_step") not in (None, int(suffix))):
        raise ValueError("invalid best model checkpoint in Trainer state")
    # Relocated runs use the checkpoint alongside the restored step. A run
    # resumed into a fresh arm can still reference its verified original arm.
    selected = checkpoint.parent / recorded.name
    if not selected.is_dir() and recorded.is_dir():
        existing = json.loads((recorded.parent / "training_manifest.json").read_bytes())
        if _run_identity(existing) != _run_identity(manifest):
            raise ValueError("best model checkpoint belongs to a different training run")
        selected = recorded
    if selected.is_symlink():
        raise ValueError("best model checkpoint cannot be a symlink")
    best = checkpoint_state(selected, resume=False)
    if best["global_step"] != int(suffix) or best["max_steps"] != state["max_steps"]:
        raise ValueError("best model checkpoint has inconsistent Trainer state")
    return selected


def _publish_terminal_checkpoint(checkpoint, config, manifest, tokenizer, candidates):
    from .sweep_storage import _clone_file
    from .tokenizer_export import final_tokenizer

    checkpoint = Path(checkpoint).resolve()
    state_path = checkpoint / "trainer_state.json"
    state = json.loads(state_path.read_bytes())
    if state["global_step"] < state["max_steps"]:
        return False
    validate_completed_schedule(state, manifest["training_config"], manifest["rows"])
    from .checkpoints import checkpoint_state
    from .terminal_adapter import _file_identity
    source = _selected_checkpoint(checkpoint, state, config, manifest)
    names = [name for name in ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin",
                               "README.md", "training_args.bin") if (source / name).is_file()]
    sources = {state_path, source / "trainer_state.json", *(source / name for name in names)}
    identities = {path: _file_identity(path) for path in sources}
    checkpoint_state(source, resume=False)

    if config.eval_data_file is not None:
        from .validation import ProgressRecorder
        recorder = ProgressRecorder(config, candidates)
        try:
            recorder.recover_progress(state["global_step"])
        finally:
            recorder.close()

    output = Path(config.output_dir)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".crsecpo-final-") as temporary:
        stage = Path(temporary)
        final_tokenizer(tokenizer).save_pretrained(stage)
        for name in names:
            mode = (source / name).lstat().st_mode
            if not stat.S_ISREG(mode):
                raise ValueError(f"checkpoint export requires a regular file: {source / name}")
            if name in ("adapter_model.safetensors", "adapter_model.bin") and mode & stat.S_IWUSR:
                try:
                    _clone_file(source / name, stage / name)
                    continue
                except OSError:
                    # Linux FICLONE can leave an empty output on unsupported mounts.
                    (stage / name).unlink(missing_ok=True)
            shutil.copyfile(source / name, stage / name)
        shutil.copyfile(state_path, stage / state_path.name)
        if any(_file_identity(path) != saved for path, saved in identities.items()):
            raise ValueError("checkpoint changed during terminal export")
        checkpoint_state(stage, resume=False)
        _install_final_files(stage, output)
    print(f"Published completed optimizer step {state['global_step']} from {checkpoint.name}")
    return True


def _install_final_files(stage, output):
    """Install staged final files with the saved Trainer state as the completion marker."""
    from .artifact_versions import _sync_directory
    marker = "trainer_state.json"
    files = [path for path in stage.rglob("*") if path.is_file()]
    for path in files:
        destination = output / path.relative_to(stage)
        if path.is_symlink() or not destination.parent.resolve().is_relative_to(output.resolve()):
            raise ValueError(f"unsafe model export path: {destination}")
        with path.open("rb") as handle:
            os.fsync(handle.fileno())
    (output / marker).unlink(missing_ok=True)
    for path in files:
        if path == stage / marker:
            continue
        destination = output / path.relative_to(stage)
        destination.parent.mkdir(parents=True, exist_ok=True)
        os.replace(path, destination)
    for name in {"adapter_model.safetensors", "adapter_model.bin"} - {path.name for path in files}:
        (output / name).unlink(missing_ok=True)
    for parent in {output / path.relative_to(stage).parent for path in files}:
        _sync_directory(parent)
    os.replace(stage / marker, output / marker)
    _sync_directory(output)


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


def _record_run(config, manifest, *, prepare_only, resume_from_checkpoint=None, manifest_path=None):
    manifest["training_config"] = _training_config_snapshot(config)
    canonical = guard_output(config, manifest, resume_from_checkpoint=resume_from_checkpoint,
                             prepare_only=prepare_only)
    # Record provenance before model creation; preserve prior manifests verbatim.
    _write_manifest_once(canonical, manifest)
    if manifest_path:
        _write_manifest_once(Path(manifest_path).expanduser(), manifest)


@watch("training and data preparation")
def main(argv: Sequence[str] | None = None) -> None:
    from ..training_cli import load_training_config, _load_tokenizer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--prepare-completed-arms", action="store_true",
                        help="Validate the three completed sweep arms and print each verified method")
    parser.add_argument("--freeze-pairs", action="store_true",
                        help="Validate and freeze one balanced common pair file; never load model weights")
    parser.add_argument("--replace-frozen-selection", action="store_true",
                        help="Archive an existing frozen selection only after its replacement is ready")
    parser.add_argument("--pair-limit", type=int, default=2048)
    parser.add_argument("--benign-fraction", type=float, default=0.5,
                        help="Fraction of the frozen set that is benign/safe pairs (0.5 = 50/50). "
                             "Raise it to add 'help the suspicious benign request' examples and curb over-refusal.")
    parser.add_argument("--data-file", help="Override the fixed training-pairs file")
    parser.add_argument("--output-dir", help="Default: CONFIG_OUTPUT_DIR/METHOD")
    parser.add_argument("--prepare", "--dry-run", action="store_true", dest="prepare_only")
    parser.add_argument("--manifest", help="Optional additional manifest path")
    parser.add_argument("--resume-from-checkpoint")
    parser.add_argument("--resume-only-checkpoints", action="store_true",
                        help="Omit the pinned tokenizer from intermediate Trainer checkpoints")
    args = parser.parse_args(argv)
    if args.resume_from_checkpoint:
        args.resume_from_checkpoint = str(Path(args.resume_from_checkpoint).expanduser().resolve())
    if args.replace_frozen_selection and not args.freeze_pairs:
        parser.error("--replace-frozen-selection requires --freeze-pairs")
    if args.prepare_completed_arms:
        if any((args.method, args.freeze_pairs, args.prepare_only, args.resume_from_checkpoint,
                args.manifest, args.resume_only_checkpoints)):
            parser.error("--prepare-completed-arms cannot be combined with a method, another mode or resume options")
        from .sweep_storage import _final_arm_complete

        # Only the method names go to the shell consumer, including when a
        # custom tokenizer or a dependency writes progress to stdout.
        verified = sys.stdout
        with redirect_stdout(sys.stderr):
            config = load_training_config(args.config)
            root = Path(args.output_dir or config.output_dir)
            config = replace(config, data_file=args.data_file or config.data_file)
            tokenizer = _load_tokenizer(config)
            common = None
            for method in ("sft", "dpo", "crsecpo"):
                if not _final_arm_complete(root / method):
                    raise ValueError(f"Missing completed training evidence for {method}")
                arm_config = replace(config, output_dir=str(root / method))
                if common is None:
                    common = _comparison_manifest(arm_config, method, tokenizer)
                _record_run(arm_config, {**common, "method": method}, prepare_only=True)
                print(method, file=verified, flush=True)
        return
    if args.freeze_pairs:
        if args.method or args.prepare_only or args.resume_from_checkpoint or args.manifest or not args.output_dir:
            parser.error("--freeze-pairs requires --output-dir and cannot be combined with training options")
    elif not args.method:
        parser.error("--method is required unless freezing pairs")
    config = load_training_config(args.config)
    config = replace(config, output_dir=args.output_dir or str(Path(config.output_dir) / args.method),
                     data_file=args.data_file or config.data_file)
    report_progress(config.output_dir, "loading the pinned tokenizer")
    tokenizer = _load_tokenizer(config)
    if args.freeze_pairs:
        report_progress(config.output_dir, "checking pair lengths and freezing the training selection")
        print(json.dumps(freeze_pairs(config, tokenizer=tokenizer, output_dir=args.output_dir,
                                      pair_limit=args.pair_limit, benign_fraction=args.benign_fraction,
                                      replace_existing=args.replace_frozen_selection), indent=2))
        return
    with nullcontext() if args.prepare_only else _training_writer(config.output_dir):
        _run_method(config, args, tokenizer)


def _run_method(config, args, tokenizer):
    record_options = {"prepare_only": args.prepare_only, "resume_from_checkpoint": args.resume_from_checkpoint,
                      "manifest_path": args.manifest}
    if args.prepare_only:
        _record_run(config, _comparison_manifest(config, args.method, tokenizer), **record_options)
        return
    report_progress(config.output_dir, f"preparing training and validation inputs for {args.method}")
    prepared = _trainer_inputs(config, args.method, tokenizer, require_selection=True)
    manifest = prepared[-1]
    with closing(prepared[3]):
        _record_run(config, manifest, **record_options)
        if args.resume_from_checkpoint and _publish_terminal_checkpoint(
                args.resume_from_checkpoint, config, manifest, tokenizer, prepared[2]):
            return
        report_progress(config.output_dir, f"loading the base and building the {args.method} trainer")
        trainer, tokenizer, _ = _build_prepared_trainer(
            config, args.method, tokenizer, *prepared, resume_only_checkpoints=args.resume_only_checkpoints)
        del prepared
        if args.resume_from_checkpoint and config.load_best_model_at_end:
            checkpoint = Path(args.resume_from_checkpoint).expanduser().resolve()
            state = json.loads((checkpoint / "trainer_state.json").read_bytes())
            if state.get("best_model_checkpoint"):
                from transformers import TrainerCallback
                best_path = _selected_checkpoint(checkpoint, state, config, manifest).resolve()

                class RestoreBestPath(TrainerCallback):
                    def on_train_begin(self, args, state, control, **kwargs):
                        state.best_model_checkpoint = str(best_path)

                trainer.add_callback(RestoreBestPath())
        report_progress(config.output_dir, f"starting {args.method} optimizer updates")
        trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
        report_progress(config.output_dir, "optimizer updates complete, publishing final adapter")
        from .tokenizer_export import final_tokenizer
        if trainer.is_world_process_zero():
            output = Path(config.output_dir)
            with tempfile.TemporaryDirectory(dir=output.parent, prefix=".crsecpo-final-") as temporary:
                stage = Path(temporary)
                card = output / "README.md"
                if card.is_file() and not card.is_symlink():
                    # PEFT updates an existing model card instead of recreating it.
                    shutil.copyfile(card, stage / card.name)
                processing = trainer.processing_class
                trainer.processing_class = final_tokenizer(processing)
                try:
                    # Retain the sweep's verified private terminal adapter path,
                    # including its live-model equivalence check and fallback.
                    save = getattr(trainer, "save_final_model", trainer.save_model)
                    save(str(stage))
                finally:
                    trainer.processing_class = processing
                trainer.state.save_to_json(str(stage / "trainer_state.json"))
                from .checkpoints import checkpoint_state
                checkpoint_state(stage, resume=False)
                _install_final_files(stage, output)


if __name__ == "__main__":
    main()
