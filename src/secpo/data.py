"""Strict preference-data validation and collation for SecPO."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import asdict, dataclass
import gzip
from io import BytesIO, TextIOWrapper
import json
from pathlib import Path
from typing import Any

from .constants import IGNORE_INDEX


_REQUIRED_FIELDS = frozenset({"prompt", "chosen", "rejected"})
_OPTIONAL_FIELDS = frozenset(
    {
        "id",
        "clean_prompt",
        "rejected_input_whole",
        "attack_goal",
        "witness",
    }
)
_ALLOWED_FIELDS = _REQUIRED_FIELDS | _OPTIONAL_FIELDS


class PreferenceSchemaError(ValueError):
    """Raised when a preference record violates the released data contract."""


@dataclass(frozen=True)
class PreferenceExample:
    """One normalized benign-reference preference pair."""

    prompt: str
    clean_prompt: str
    chosen: str
    rejected: str
    id: str | None = None
    attack_goal: str | None = None
    witness: str | None = None

    def to_dict(self) -> dict[str, str]:
        """Return a JSON- and ``datasets``-compatible representation."""

        record = asdict(self)
        for optional in ("id", "attack_goal", "witness"):
            if record[optional] is None:
                del record[optional]
        return record


def _where(row_index: int | None) -> str:
    return "record" if row_index is None else f"record {row_index}"


def _require_nonempty_string(
    record: Mapping[str, Any],
    field: str,
    *,
    row_index: int | None,
) -> str:
    value = record.get(field)
    if not isinstance(value, str):
        raise PreferenceSchemaError(
            f"{_where(row_index)} field {field!r} must be a string"
        )
    if not value.strip():
        raise PreferenceSchemaError(
            f"{_where(row_index)} field {field!r} must not be empty"
        )
    return value


def derive_clean_prompt(
    prompt: str,
    rejected_input_whole: str,
    *,
    row_index: int | None = None,
) -> str:
    """Remove exactly one injection occurrence from an attacked prompt.

    Failing when the occurrence is absent or ambiguous avoids silently
    constructing the wrong reference prompt.
    """

    if not isinstance(prompt, str) or not prompt.strip():
        raise PreferenceSchemaError(
            f"{_where(row_index)} field 'prompt' must be a non-empty string"
        )
    if not isinstance(rejected_input_whole, str) or not rejected_input_whole:
        raise PreferenceSchemaError(
            f"{_where(row_index)} field 'rejected_input_whole' must be a "
            "non-empty string"
        )
    occurrences = prompt.count(rejected_input_whole)
    if occurrences != 1:
        raise PreferenceSchemaError(
            f"{_where(row_index)} injection must occur exactly once in 'prompt'; "
            f"found {occurrences}"
        )
    clean_prompt = prompt.replace(rejected_input_whole, "", 1)
    if not clean_prompt.strip():
        raise PreferenceSchemaError(
            f"{_where(row_index)} injection removal produced an empty clean prompt"
        )
    return clean_prompt


def _validate_single_deletion(
    prompt: str,
    clean_prompt: str,
    *,
    row_index: int | None = None,
) -> None:
    """Require ``clean_prompt`` to remove one contiguous span from ``prompt``."""

    if len(clean_prompt) >= len(prompt):
        raise PreferenceSchemaError(
            f"{_where(row_index)} clean prompt must be shorter than the attacked "
            "prompt by one removed injection"
        )

    prefix_length = 0
    shared_limit = min(len(prompt), len(clean_prompt))
    while (
        prefix_length < shared_limit
        and prompt[prefix_length] == clean_prompt[prefix_length]
    ):
        prefix_length += 1

    suffix_length = 0
    clean_remaining = len(clean_prompt) - prefix_length
    while (
        suffix_length < clean_remaining
        and prompt[len(prompt) - 1 - suffix_length]
        == clean_prompt[len(clean_prompt) - 1 - suffix_length]
    ):
        suffix_length += 1

    deleted_end = len(prompt) - suffix_length
    deleted = prompt[prefix_length:deleted_end]
    reconstructed = prompt[:prefix_length] + prompt[deleted_end:]
    if not deleted or reconstructed != clean_prompt:
        raise PreferenceSchemaError(
            f"{_where(row_index)} clean prompt must equal the attacked prompt "
            "with one contiguous injection removed"
        )


def validate_preference_record(
    record: Mapping[str, Any],
    *,
    row_index: int | None = None,
    allow_arbitrary_reference: bool = False,
) -> PreferenceExample:
    """Validate and normalize one input record.

    A record must provide ``prompt``, ``chosen``, and ``rejected``, plus either
    an explicit ``clean_prompt`` or the exact injected substring in
    ``rejected_input_whole``. If both clean representations are present, they
    must agree byte-for-byte. Unknown fields are rejected. The explicit
    ``allow_arbitrary_reference`` opt-in permits non-deletion reference contexts;
    the released deletion invariant remains the default.
    """

    if not isinstance(record, Mapping):
        raise PreferenceSchemaError(f"{_where(row_index)} must be a JSON object")

    field_names = set(record)
    unknown = field_names - _ALLOWED_FIELDS
    if unknown:
        raise PreferenceSchemaError(
            f"{_where(row_index)} has unknown fields: {sorted(unknown)}"
        )
    missing = _REQUIRED_FIELDS - field_names
    if missing:
        raise PreferenceSchemaError(
            f"{_where(row_index)} is missing required fields: {sorted(missing)}"
        )

    prompt = _require_nonempty_string(record, "prompt", row_index=row_index)
    chosen = _require_nonempty_string(record, "chosen", row_index=row_index)
    rejected = _require_nonempty_string(record, "rejected", row_index=row_index)
    if chosen == rejected:
        raise PreferenceSchemaError(
            f"{_where(row_index)} chosen and rejected responses must differ"
        )

    clean_value = record.get("clean_prompt")
    injection_value = record.get("rejected_input_whole")
    has_clean = clean_value is not None
    has_injection = injection_value is not None
    if not has_clean and not has_injection:
        raise PreferenceSchemaError(
            f"{_where(row_index)} must contain 'clean_prompt' or "
            "'rejected_input_whole'"
        )

    derived_clean: str | None = None
    if has_injection:
        derived_clean = derive_clean_prompt(
            prompt,
            injection_value,
            row_index=row_index,
        )

    if has_clean:
        clean_prompt = _require_nonempty_string(
            record,
            "clean_prompt",
            row_index=row_index,
        )
        if derived_clean is not None and clean_prompt != derived_clean:
            raise PreferenceSchemaError(
                f"{_where(row_index)} explicit clean prompt does not match exact "
                "injection removal"
            )
    else:
        assert derived_clean is not None
        clean_prompt = derived_clean

    if not allow_arbitrary_reference:
        _validate_single_deletion(
            prompt,
            clean_prompt,
            row_index=row_index,
        )

    example_id = record.get("id")
    # ``datasets.Dataset`` represents a missing value as None when only some
    # source rows provide an id, so None is treated exactly like omission.
    if example_id is not None:
        if not isinstance(example_id, str) or not example_id.strip():
            raise PreferenceSchemaError(
                f"{_where(row_index)} field 'id' must be a non-empty string"
            )

    optional_text: dict[str, str | None] = {}
    for field in ("attack_goal", "witness"):
        value = record.get(field)
        if value is not None:
            value = _require_nonempty_string(record, field, row_index=row_index)
        optional_text[field] = value

    return PreferenceExample(
        id=example_id,
        prompt=prompt,
        clean_prompt=clean_prompt,
        chosen=chosen,
        rejected=rejected,
        attack_goal=optional_text["attack_goal"],
        witness=optional_text["witness"],
    )


def _json_line_values(stream, path: Path) -> Iterator[Any]:
    seen = False
    for number, line in enumerate(stream, start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as error:
            raise PreferenceSchemaError(
                f"invalid JSON on line {number} of {path}: {error.msg}"
            ) from error
        seen = True
        yield value
    if not seen:
        raise PreferenceSchemaError(f"input file is empty: {path}")


def iter_json_records(path: Path, *, payload: bytes | None = None) -> Iterator[Any]:
    """Parse ordinary JSONL incrementally, preserving object and array input support."""
    filename = path.name.lower()
    try:
        with ExitStack() as streams:
            binary = streams.enter_context(path.open("rb") if payload is None else BytesIO(payload))
            if filename.endswith((".jsonl.gz", ".json.gz")):
                binary = streams.enter_context(gzip.GzipFile(fileobj=binary))
            stream = streams.enter_context(TextIOWrapper(binary, encoding="utf-8"))

            if filename.endswith((".jsonl", ".jsonl.gz")):
                rows = _json_line_values(stream, path)
                try:
                    first = next(rows)
                except PreferenceSchemaError:
                    first = None
                if isinstance(first, dict):
                    yield first
                    yield from rows
                    return
                # Older exports can contain an array or a pretty-printed
                # object under a JSONL filename. Retain that format detection.
                del first, rows
                stream.seek(0)

            try:
                value = json.load(stream)
            except json.JSONDecodeError:
                pass
            else:
                if isinstance(value, list):
                    yield from value
                elif isinstance(value, dict):
                    yield value
                else:
                    raise PreferenceSchemaError(
                        f"top-level JSON in {path} must be an object or an array of objects"
                    )
                return
            stream.seek(0)
            yield from _json_line_values(stream, path)
    except (EOFError, OSError, UnicodeDecodeError) as error:
        raise PreferenceSchemaError(
            f"could not read input file {path}: {error}"
        ) from error


def _read_json_records(path: Path, *, payload: bytes | None = None) -> list[Any]:
    return list(iter_json_records(path, payload=payload))


def load_preference_dataset(path: str | Path) -> Any:
    """Load a validated JSON/JSONL file as a Hugging Face ``Dataset``."""

    source = Path(path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"preference data file does not exist: {source}")

    columns: dict[str, list] = {name: [] for name in PreferenceExample.__dataclass_fields__}
    seen_ids: set[str] = set()
    for index, record in enumerate(iter_json_records(source)):
        example = validate_preference_record(record, row_index=index)
        if example.id is not None:
            if example.id in seen_ids:
                raise PreferenceSchemaError("preference record ids must be unique")
            seen_ids.add(example.id)
        for name, column in columns.items():
            column.append(getattr(example, name))
    if not columns["prompt"]:
        raise PreferenceSchemaError(f"preference file contains no records: {source}")
    for name in ("id", "attack_goal", "witness"):
        if all(value is None for value in columns[name]):
            del columns[name]

    try:
        from datasets import Dataset
    except ImportError as error:  # pragma: no cover - installation error path
        raise RuntimeError(
            "load_preference_dataset requires the 'datasets' package"
        ) from error
    return Dataset.from_dict(columns)


def _retained_prompt_length(prompt_length, response_length, max_length, truncate_prompt):
    if not isinstance(max_length, int) or isinstance(max_length, bool) or max_length < 2:
        raise ValueError(f"max_length must be an integer >= 2, got {max_length!r}")
    if not prompt_length:
        raise ValueError("the tokenized prompt must not be empty")
    if not response_length:
        raise ValueError("the tokenized response must not be empty")
    if response_length >= max_length:
        raise ValueError(
            f"response has {response_length} tokens but max_length={max_length}; "
            "responses are not truncated"
        )
    if not truncate_prompt and prompt_length + response_length > max_length:
        raise ValueError(
            f"full sequence has {prompt_length + response_length} tokens but "
            f"max_length={max_length}; prompt truncation is disabled"
        )
    return min(prompt_length, max_length - response_length)


def build_input_and_labels(
    prompt_ids: Sequence[int],
    response_ids: Sequence[int],
    max_length: int,
    *,
    truncate_prompt: bool = True,
) -> tuple[list[int], list[int]]:
    """Join a prompt and response, left-truncating only the prompt.

    At least one prompt token is retained so that the first response token has
    causal context. Responses are never silently truncated. Set
    ``truncate_prompt=False`` to fail when the full sequence exceeds the budget.
    """
    prompt, response = list(prompt_ids), list(response_ids)
    retained = _retained_prompt_length(len(prompt), len(response), max_length, truncate_prompt)
    prompt = prompt[-retained:]
    input_ids = prompt + response
    labels = [IGNORE_INDEX] * len(prompt) + response
    return input_ids, labels


@dataclass
class BenignReferenceCollator:
    """Tokenize four SecPO forward paths and right-pad each independently."""

    tokenizer: Any
    max_length: int
    max_prompt_length: int | None = None
    append_eos: bool = True
    allow_arbitrary_reference: bool = False
    truncate_prompt: bool = True

    def __post_init__(self) -> None:
        if (
            not isinstance(self.max_length, int)
            or isinstance(self.max_length, bool)
            or self.max_length < 2
        ):
            raise ValueError("max_length must be an integer >= 2")
        if self.max_prompt_length is not None and (
            not isinstance(self.max_prompt_length, int)
            or isinstance(self.max_prompt_length, bool)
            or self.max_prompt_length < 1
        ):
            raise ValueError("max_prompt_length must be a positive integer or None")
        self.pad_token_id = getattr(self.tokenizer, "pad_token_id", None)
        if self.pad_token_id is None:
            raise ValueError("tokenizer.pad_token_id must be configured")
        self.eos_token_id = getattr(self.tokenizer, "eos_token_id", None)
        if self.append_eos and self.eos_token_id is None:
            raise ValueError(
                "tokenizer.eos_token_id must be configured when append_eos=True"
            )

    def _tokenize(self, text: str) -> list[int]:
        import torch

        encoded = self.tokenizer(text, add_special_tokens=False)
        if not isinstance(encoded, Mapping) or "input_ids" not in encoded:
            raise TypeError("tokenizer output must be a mapping containing input_ids")
        input_ids = encoded["input_ids"]
        if isinstance(input_ids, torch.Tensor):
            input_ids = input_ids.tolist()
        if (
            not isinstance(input_ids, Sequence)
            or isinstance(input_ids, (str, bytes))
            or any(not isinstance(token, int) for token in input_ids)
        ):
            raise TypeError("tokenizer input_ids must be a flat sequence of integers")
        if not input_ids:
            raise ValueError("tokenizer produced an empty token sequence")
        return list(input_ids)

    def _tokenize_response(self, text: str) -> list[int]:
        input_ids = self._tokenize(text)
        if self.append_eos and input_ids[-1] != self.eos_token_id:
            input_ids.append(self.eos_token_id)
        return input_ids

    def __call__(
        self,
        features: list[Mapping[str, Any]],
    ) -> dict[str, torch.Tensor]:
        return self._collate(features)

    def _collate(self, features, *, same_reference=False, chosen_only=False):
        import numpy as np
        import torch

        if not features:
            raise ValueError("cannot collate an empty batch")

        blocks = {"policy_chosen": []}
        if not chosen_only:
            blocks["policy_rejected"] = []
        if not same_reference:
            blocks.update(reference_chosen=[], reference_rejected=[])

        for row_index, raw_feature in enumerate(features):
            example = validate_preference_record(
                raw_feature, row_index=row_index,
                allow_arbitrary_reference=self.allow_arbitrary_reference,
            )
            attacked_prompt = self._tokenize(example.prompt)
            clean_prompt = attacked_prompt if same_reference else self._tokenize(example.clean_prompt)
            chosen = self._tokenize_response(example.chosen)
            rejected = self._tokenize_response(example.rejected)

            if self.max_prompt_length is not None:
                prompt_lengths = {
                    "prompt": len(attacked_prompt),
                    "clean_prompt": len(clean_prompt),
                }
                too_long = {
                    name: length
                    for name, length in prompt_lengths.items()
                    if length > self.max_prompt_length
                }
                if too_long:
                    raise ValueError(
                        f"record {row_index} exceeds max_prompt_length="
                        f"{self.max_prompt_length}: {too_long}"
                    )

            pairs = {
                "policy_chosen": (attacked_prompt, chosen),
                "policy_rejected": (attacked_prompt, rejected),
            }
            if not same_reference:
                pairs.update(reference_chosen=(clean_prompt, chosen),
                             reference_rejected=(clean_prompt, rejected))
            for name, (prompt_ids, response_ids) in pairs.items():
                # Validate both completions even when SFT only trains on the chosen one.
                retained = _retained_prompt_length(len(prompt_ids), len(response_ids),
                                                   self.max_length, self.truncate_prompt)
                if name in blocks:
                    blocks[name].append((prompt_ids, retained, response_ids))

        batch: dict[str, torch.Tensor] = {}
        for name, rows in blocks.items():
            width = max(retained + len(response) for _, retained, response in rows)
            shape = (len(rows), width)
            input_ids = np.full(shape, self.pad_token_id, dtype=np.int64)
            labels = np.full(shape, IGNORE_INDEX, dtype=np.int64)
            attention_mask = np.zeros(shape, dtype=np.int64)
            for row, (prompt, retained, response) in enumerate(rows):
                end = retained + len(response)
                # Copy packed token buffers directly into their final batch.
                input_ids[row, :retained] = prompt if retained == len(prompt) else prompt[-retained:]
                input_ids[row, retained:end] = response
                labels[row, retained:end] = input_ids[row, retained:end]
                attention_mask[row, :end] = 1  # EOS can share its ID with padding.
            batch[f"{name}_input_ids"] = torch.as_tensor(input_ids)
            batch[f"{name}_attention_mask"] = torch.as_tensor(attention_mask)
            batch[f"{name}_labels"] = torch.as_tensor(labels)
        return batch
