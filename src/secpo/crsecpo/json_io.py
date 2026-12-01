"""JSON readers and atomic artifact writers shared by the CRSecPO workflow."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
import gzip
from io import BytesIO
import hashlib
import json
import os
from pathlib import Path
import shutil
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

def archived_jsonl_path(path):
    path = Path(path)
    return next((path.with_name(path.name + suffix) for suffix in (".gz", ".refs.gz")
                 if path.with_name(path.name + suffix).is_file()), None)


def _open_archive(path):
    if path.name.endswith(".refs.gz"):
        from .eval_archive import decode_reference_archive
        return BytesIO(decode_reference_archive(path))
    return gzip.open(path, "rb")


def _open_jsonl(path):
    path = Path(path)
    if path.suffix == ".gz":
        return _open_archive(path)
    try:
        return path.open("rb")
    except FileNotFoundError:
        if (archived := archived_jsonl_path(path)) is not None:
            return _open_archive(archived)
        raise


def read_jsonl_bytes(path: str | Path) -> bytes:
    """Return the original JSONL bytes from a live or archived file."""
    path = Path(path)
    if path.suffix == ".gz":
        with _open_archive(path) as handle:
            return handle.read()
    try:
        return path.read_bytes()
    except FileNotFoundError:
        if (archived := archived_jsonl_path(path)) is None:
            raise
        with _open_archive(archived) as handle:
            return handle.read()


def copy_jsonl_bytes(path, destination):
    """Restore a journal directly into a binary sink, verifying reference archives as they stream."""
    path = Path(path)
    if not path.is_file():
        path = archived_jsonl_path(path) or path
    if path.name.endswith(".refs.gz"):
        from .eval_archive import reference_archive_sha256
        reference_archive_sha256(path, write=destination.write)
    else:
        with _open_jsonl(path) as source:
            shutil.copyfileobj(source, destination, length=65536)


def logical_jsonl_sha256(path: str | Path) -> str:
    """Hash the original JSONL bytes without loading them all into memory."""
    path = Path(path)
    if path.name.endswith(".refs.gz"):
        from .eval_archive import reference_archive_sha256
        return reference_archive_sha256(path).hex()
    try:
        with (gzip.open(path, "rb") if path.suffix == ".gz" else path.open("rb")) as handle:
            return hashlib.file_digest(handle, "sha256").hexdigest()
    except FileNotFoundError:
        if path.suffix == ".gz" or (archived := archived_jsonl_path(path)) is None:
            raise
        return logical_jsonl_sha256(archived)


def jsonl_objects(lines: Iterable[bytes], source: Path) -> Iterator[dict[str, Any]]:
    """Validate one UTF-8 JSON object at a time without splitting on Unicode separators."""
    seen = False
    for line_number, raw in enumerate(lines, start=1):
        try:
            line = raw.decode("utf-8")
        except UnicodeError as error:
            raise ValueError(f"could not read input JSONL {source}: {error}") from error
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{source}:{line_number}: invalid JSONL: {error.msg}") from error
        if not isinstance(value, dict):
            raise ValueError(f"{source}:{line_number}: row must be a JSON object")
        seen = True
        yield value
    if not seen:
        raise ValueError(f"input JSONL contains no rows: {source}")


def iter_jsonl(path: str | Path, *, payload: bytes | None = None) -> Iterator[dict[str, Any]]:
    """Stream strict UTF-8 JSON objects, including from archived journals."""
    source = Path(path)
    try:
        with (_open_jsonl(source) if payload is None else BytesIO(payload)) as handle:
            yield from jsonl_objects(handle, source)
    except (OSError, EOFError) as error:
        raise ValueError(f"could not read input JSONL {source}: {error}") from error


def load_jsonl(path: str | Path, *, payload: bytes | None = None) -> list[dict[str, Any]]:
    return list(iter_jsonl(path, payload=payload))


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


def atomic_write_json(path: str | Path, value: Mapping[str, Any], *, sort_keys: bool = True) -> None:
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
            json.dump(value, handle, indent=2, sort_keys=sort_keys, allow_nan=False)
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
