"""JSON readers and atomic artifact writers shared by the CRSecPO workflow."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager, nullcontext
import gzip
from io import BufferedReader, BytesIO, RawIOBase
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

from ..data import iter_json_records


@contextmanager
def stage_file(destination: Path):
    """Publish a fully written file atomically on the destination filesystem."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
        staged = Path(scratch) / destination.name
        yield staged
        with staged.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(staged, destination)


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


def has_chunked_journal(path):
    if Path(path).suffix != ".jsonl":
        return False
    from .journal_backup import has_chunk_backup
    return has_chunk_backup(path)


def _journal_read_lock(path):
    from .journal_backup import STORE_NAME, is_active_journal, journal_lock

    path = Path(path)
    if path.suffix == ".jsonl" and (is_active_journal(Path("pairs", path.name))
            or is_active_journal(Path("eval", "base", path.name)) or (path.parent / STORE_NAME).is_dir()):
        return journal_lock(path)
    return nullcontext()


def has_stored_jsonl(path):
    return Path(path).is_file() or has_chunked_journal(path) or archived_jsonl_path(path) is not None


class _JournalChunkReader(RawIOBase):
    def __init__(self, path):
        from .journal_backup import iter_chunk_backup
        self.chunks = iter_chunk_backup(path)
        self.pending = memoryview(b"")

    def readable(self):
        return True

    def readinto(self, target):
        if not self.pending:
            self.pending = memoryview(next(self.chunks, b""))
        count = min(len(target), len(self.pending))
        target[:count] = self.pending[:count]
        self.pending = self.pending[count:]
        return count

    def close(self):
        self.chunks.close()
        super().close()


def _verified_reader(restore):
    # Iterators can stop at the first row. Verify all bytes first, spilling
    # large reconstructed streams to temporary disk.
    handle = tempfile.SpooledTemporaryFile(max_size=1024 * 1024)
    try:
        restore(handle.write)
        handle.seek(0)
        return handle
    except BaseException:
        handle.close()
        raise


def _open_archive(path):
    if path.name.endswith(".refs.gz"):
        from .eval_archive import reference_archive_sha256
        return _verified_reader(lambda write: reference_archive_sha256(path, write=write))
    return gzip.open(path, "rb")


def _archive_bytes(path):
    if path.name.endswith(".refs.gz"):
        from .eval_archive import decode_reference_archive
        return decode_reference_archive(path)
    with gzip.open(path, "rb") as handle:
        return handle.read()


def _aggregate_result(path):
    """Return a verified reconstruction function only for an aggregate results path."""
    if path.name != "results.jsonl":
        return None
    directory = path.parent
    if not ((directory / "aggregate_manifest.json").is_file() or (directory / "results.refs.json").is_file()
            or (directory / "results.jsonl.crsecpo-versions/current/results.refs.json").is_file()):
        return None
    from .aggregate_results import read_reference, verify_reference
    from .artifact_versions import committed_version

    if directory.parent.name == "results.jsonl.crsecpo-versions":
        # A caller may have pinned an earlier private generation. Never
        # substitute the public current pointer for that requested snapshot.
        version = directory.resolve()
        directory = directory.parent.parent.resolve()
        if version.parent != directory / "results.jsonl.crsecpo-versions":
            raise ValueError(f"invalid aggregate result version: {version}")
    else:
        directory = directory.resolve()
        version = committed_version(directory / "results.jsonl")
    reference = read_reference(directory, version)
    if reference is None:
        return None
    return lambda write=None: verify_reference(reference, directory, write=write)


def _open_jsonl(path):
    path = Path(path)
    if (restore := _aggregate_result(path)) is not None:
        return _verified_reader(restore)
    if path.suffix == ".gz":
        return _open_archive(path)
    if has_chunked_journal(path):
        return BufferedReader(_JournalChunkReader(path))
    try:
        return path.open("rb")
    except FileNotFoundError:
        if (archived := archived_jsonl_path(path)) is not None:
            return _open_archive(archived)
        raise


def read_jsonl_bytes(path: str | Path) -> bytes:
    """Return the original JSONL bytes from a live or archived file."""
    path = Path(path)
    with _journal_read_lock(path):
        if (restore := _aggregate_result(path)) is not None:
            with BytesIO() as output:
                restore(output.write)
                return output.getvalue()
        if has_chunked_journal(path):
            from .journal_backup import copy_chunk_backup
            with BytesIO() as output:
                copy_chunk_backup(path, output)
                return output.getvalue()
        if path.suffix == ".gz":
            return _archive_bytes(path)
        try:
            return path.read_bytes()
        except FileNotFoundError:
            if (archived := archived_jsonl_path(path)) is None:
                raise
            return _archive_bytes(archived)


def copy_jsonl_bytes(path, destination, *, return_sha256=False):
    """Restore verified logical bytes and optionally hash the same forward pass."""
    path = Path(path)
    with _journal_read_lock(path):
        if (restore := _aggregate_result(path)) is not None:
            checksum = restore(destination.write)
        elif has_chunked_journal(path):
            from .journal_backup import copy_chunk_backup
            checksum = copy_chunk_backup(path, destination).hex()
        else:
            if not path.is_file():
                path = archived_jsonl_path(path) or path
            if path.name.endswith(".refs.gz"):
                from .eval_archive import reference_archive_sha256
                checksum = reference_archive_sha256(path, write=destination.write).hex()
            else:
                with _open_jsonl(path) as source:
                    if not return_sha256:
                        shutil.copyfileobj(source, destination, length=65536)
                        return None
                    digest = hashlib.sha256()
                    while chunk := source.read(256 * 1024):
                        destination.write(chunk)
                        digest.update(chunk)
                    checksum = digest.hexdigest()
        return checksum if return_sha256 else None


def logical_jsonl_sha256(path: str | Path) -> str:
    """Hash the original JSONL bytes without loading them all into memory."""
    path = Path(path)
    with _journal_read_lock(path):
        if (restore := _aggregate_result(path)) is not None:
            return restore()
        if has_chunked_journal(path):
            from .journal_backup import copy_chunk_backup
            return copy_chunk_backup(path).hex()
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
        with _journal_read_lock(source) if payload is None else nullcontext():
            with (_open_jsonl(source) if payload is None else BytesIO(payload)) as handle:
                yield from jsonl_objects(handle, source)
    except (OSError, EOFError) as error:
        raise ValueError(f"could not read input JSONL {source}: {error}") from error


def load_jsonl(path: str | Path, *, payload: bytes | None = None) -> list[dict[str, Any]]:
    return list(iter_jsonl(path, payload=payload))


def encode_jsonl_row(row):
    return (_canonical_json(row) + "\n").encode("utf-8")


def atomic_write_jsonl(rows: Iterable[Mapping[str, Any]], path: str | Path, *,
                       before_replace: Callable[[], None] | None = None,
                       return_sha256: bool = False) -> str | None:
    """Atomically write deterministic UTF-8 JSONL."""

    checksum = hashlib.sha256() if return_sha256 else None
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_name = handle.name
            for row in rows:
                encoded = encode_jsonl_row(row)
                handle.write(encoded)
                if checksum is not None:
                    checksum.update(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        if before_replace is not None:
            before_replace()
        os.replace(temporary_name, destination)
        temporary_name = None
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)
    return checksum.hexdigest() if checksum is not None else None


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
    records = []
    for row in iter_json_records(source):
        if not isinstance(row, dict):
            raise ValueError(f"{source}: every record must be a JSON object")
        records.append(row)
    return records


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()
