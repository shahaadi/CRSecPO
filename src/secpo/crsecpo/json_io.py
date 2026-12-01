"""JSON readers and atomic artifact writers shared by the CRSecPO workflow."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
import gzip
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )

def load_jsonl(path: str | Path, *, payload: bytes | None = None) -> list[dict[str, Any]]:
    """Read strict UTF-8 JSONL containing one object per non-empty line."""

    source = Path(path)
    try:
        content = source.read_bytes() if payload is None else payload
        lines = content.decode("utf-8").split("\n")
    except (OSError, UnicodeError) as error:
        raise ValueError(f"could not read input JSONL {source}: {error}") from error
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"{source}:{line_number}: invalid JSONL: {error.msg}"
            ) from error
        if not isinstance(value, Mapping):
            raise ValueError(f"{source}:{line_number}: row must be a JSON object")
        rows.append(dict(value))
    if not rows:
        raise ValueError(f"input JSONL contains no rows: {source}")
    return rows

def atomic_write_jsonl(rows: Iterable[Mapping[str, Any]], path: str | Path, *,
                       before_replace: Callable[[], None] | None = None) -> None:
    """Atomically write deterministic UTF-8 JSONL."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_name = handle.name
            for row in rows:
                handle.write(_canonical_json(row))
                handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        if before_replace is not None:
            before_replace()
        os.replace(temporary_name, destination)
        temporary_name = None
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)


def atomic_write_json(path: str | Path, value: Mapping[str, Any]) -> None:
    """Atomically replace ``path`` with formatted, standards-compliant JSON."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_name = handle.name
            json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, destination)
        temporary_name = None
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)


def load_json_records(path: str | Path) -> list[dict[str, Any]]:
    """Load a JSON object/array or JSONL file, optionally gzip-compressed."""

    source = Path(path)
    try:
        if source.name.casefold().endswith((".json.gz", ".jsonl.gz")):
            with gzip.open(source, "rt", encoding="utf-8") as handle:
                text = handle.read()
        else:
            text = source.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        raise ValueError(f"could not read {source}: {error}") from error
    if not text.strip():
        raise ValueError(f"input is empty: {source}")

    try:
        decoded = json.loads(text)
    except json.JSONDecodeError:
        decoded = []
        for line_number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                decoded.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"{source}:{line_number}: invalid JSONL: {error.msg}"
                ) from error
    if isinstance(decoded, Mapping):
        decoded = [decoded]
    if not isinstance(decoded, list):
        raise ValueError(f"{source}: top-level JSON must be an object or array")
    if any(not isinstance(record, Mapping) for record in decoded):
        raise ValueError(f"{source}: every record must be a JSON object")
    return [dict(record) for record in decoded]


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()
