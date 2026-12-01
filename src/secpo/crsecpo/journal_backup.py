"""Verified incremental Drive snapshots of active generation and grading journals."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import tempfile
import threading

from .json_io import atomic_write_json


STORE_NAME = ".crsecpo-journal-chunks"
CHUNK_SIZE = 4 * 1024 * 1024
MIN_SIZE = 8 * 1024 * 1024
_HASH = re.compile(r"[0-9a-f]{64}")
_HELD = threading.local()


def separate_trees(source, destination):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source.is_relative_to(destination) or destination.is_relative_to(source):
        raise ValueError(f"Backup and work must be separate directories: {source}, {destination}")
    return source, destination


def is_active_journal(relative_path, mode="backup"):
    path = Path(relative_path)
    if mode == "shared_teacher":
        return len(path.parts) == 1 and bool(re.fullmatch(r"(?:train|validation)_teacher\.jsonl", path.name))
    if path.parts[:-1] == ("pairs",):
        return bool(re.fullmatch(r"(?:train|validation)_(?:ordinary|teacher|journal)\.jsonl", path.name))
    return (len(path.parts) > 2 and path.parts[0] in {"eval", "checkpoints"}
            and bool(re.fullmatch(r"(?:generation_[0-9a-f]+|judge_requests)\.jsonl", path.name)))


def manifest_path(journal):
    journal = Path(journal)
    return journal.parent / STORE_NAME / journal.name / "manifest.json"


def has_chunk_backup(journal):
    path = manifest_path(journal)
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(info.st_mode) or path.parent.is_symlink() or path.parent.parent.is_symlink():
        raise ValueError(f"Invalid journal backup manifest: {path}")
    return True


@contextmanager
def _lock(journal, namespace):
    """Serialize readers, publishers, and cleanup on one host across backup modes."""
    journal = Path(journal)
    key = namespace + hashlib.sha256(os.fsencode(journal.parent.resolve() / journal.name)).hexdigest()[:3]
    held = getattr(_HELD, "locks", None)
    if held is None:
        held = _HELD.locks = set()
    if key in held:
        yield
        return
    root = Path(tempfile.gettempdir()) / f".crsecpo-journal-locks-{os.getuid()}"
    root.mkdir(mode=0o700, exist_ok=True)
    info = root.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError(f"Invalid local journal lock directory: {root}")
    with (root / key).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        held.add(key)
        try:
            yield
        finally:
            held.remove(key)


def journal_lock(journal):
    return _lock(journal, "journal-")


def mirror_lock(pairs_directory):
    """Cover flat-file rsync and chunk publication for overlapping full and teacher backups."""
    return _lock(pairs_directory, "mirror-")


def _read_manifest(journal):
    if not has_chunk_backup(journal):
        raise FileNotFoundError(manifest_path(journal))
    path = manifest_path(journal)
    manifest = json.loads(path.read_bytes())
    if not isinstance(manifest, dict):
        raise ValueError(f"Invalid journal backup manifest: {path}")
    size, block, ids = (manifest.get(k) for k in ("size", "chunk_size", "chunks"))
    if (manifest.get("version") != 1 or type(size) is not int or size < 0 or type(block) is not int
            or not 0 < block <= 64 * 1024 * 1024 or not isinstance(ids, list)
            or len(ids) != (size + block - 1) // block
            or any(not isinstance(h, str) or not _HASH.fullmatch(h) for h in ids)
            or not isinstance(manifest.get("sha256"), str) or not _HASH.fullmatch(manifest["sha256"])):
        raise ValueError(f"Invalid journal backup manifest: {path}")
    return manifest


def chunk_backup_identity(journal):
    with journal_lock(journal):
        manifest = _read_manifest(journal)
        return manifest["size"], bytes.fromhex(manifest["sha256"])


def chunk_backup_sha256(journal):
    return chunk_backup_identity(journal)[1]


@contextmanager
def _open_regular(path):
    # Never follow an entry rotated to a symlink or wait on a replacement FIFO.
    def opener(name, flags):
        return os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK)
    with open(path, "rb", opener=opener) as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise ValueError(f"Expected a regular journal backup file: {path}")
        yield handle


def _blocks(journal, manifest, on_verified_chunk=None):
    store = manifest_path(journal).parent
    remaining = manifest["size"]
    whole = hashlib.sha256()
    for digest in manifest["chunks"]:
        path = store / (digest + ".chunk")
        length = min(remaining, manifest["chunk_size"])
        with _open_regular(path) as handle:
            info = os.fstat(handle.fileno())
            if info.st_size != length:
                raise ValueError(f"Invalid journal backup chunk: {path}")
            data = handle.read(length)
        if len(data) != length or hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Journal backup checksum mismatch: {path}")
        if on_verified_chunk is not None:
            on_verified_chunk(path, _file_version(info))
        whole.update(data)
        remaining -= length
        yield data
    if whole.hexdigest() != manifest["sha256"]:
        raise ValueError(f"Journal backup checksum mismatch: {journal}")


def iter_chunk_backup(journal):
    """Yield verified blocks and verify the logical journal checksum at EOF."""
    with journal_lock(journal):
        yield from _blocks(journal, _read_manifest(journal))


def copy_chunk_backup(journal, destination=None, *, on_verified_chunk=None):
    """Copy verified journal bytes to a binary sink and return their raw SHA-256."""
    with journal_lock(journal):
        manifest = _read_manifest(journal)
        for data in _blocks(journal, manifest, on_verified_chunk):
            if destination is not None:
                destination.write(data)
        return bytes.fromhex(manifest["sha256"])


def _file_version(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _cleanup(store, retained):
    # Remove superseded tails and uncommitted chunks left by an interrupted backup.
    for path in store.iterdir():
        if ((path.suffix == ".chunk" and _HASH.fullmatch(path.stem) and path.stem not in retained)
                or (path.name.startswith((".chunk-stage-", ".manifest.json.")) and path.suffix == ".tmp")):
            path.unlink()


def _write_chunk(path, data):
    staged = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".chunk-stage-", suffix=".tmp",
                                         delete=False) as handle:
            staged = Path(handle.name)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(staged, path)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def _verify_snapshot(source, handle, initial, expected):
    current = _file_version(os.fstat(handle.fileno()))
    path = _file_version(source.lstat())
    if initial == current == path:
        return
    if initial[:2] == current[:2] == path[:2] and min(current[2], path[2]) > initial[2]:
        # Writers may append while Drive uploads. Only the prefix present at
        # snapshot start is committed, and only if all those bytes still match.
        handle.seek(0)
        remaining = initial[2]
        prefix = hashlib.sha256()
        while remaining:
            data = handle.read(min(1024 * 1024, remaining))
            if not data:
                break
            prefix.update(data)
            remaining -= len(data)
        if not remaining and prefix.digest() == expected and _file_version(source.lstat())[:2] == initial[:2]:
            return
    raise ValueError(f"Journal changed during backup: {source}")


def _inventory(source, handle, size, block, publish_chunk):
    whole = hashlib.sha256()
    ids, seen = [], set()
    remaining = size
    parallel = (block >= 1024 * 1024 and size >= 8 * 1024 * 1024
                and (getattr(os, "process_cpu_count", os.cpu_count)() or 1) > 1)
    # hashlib releases the GIL on these buffers. Both digests see the same
    # immutable bytes, with at most one chunk submitted to the worker.
    with (ThreadPoolExecutor(max_workers=1) if parallel else nullcontext()) as worker:
        while remaining:
            length = min(remaining, block)
            data = handle.read(length)
            if len(data) != length:
                raise ValueError(f"Journal changed during backup: {source}")
            task = worker.submit(hashlib.sha256, data) if worker else None
            whole.update(data)
            digest = (task.result() if task else hashlib.sha256(data)).hexdigest()
            ids.append(digest)
            if digest not in seen:
                publish_chunk(digest, data)
                seen.add(digest)
            remaining -= length
    return whole, ids, seen


def publish_journal(source, journal, *, verify_existing=True):
    """Publish a stable local snapshot. The manifest is the only commit point."""
    source, journal = Path(source), Path(journal)
    with journal_lock(journal):
        path = manifest_path(journal)
        store = path.parent
        if source.is_symlink() or journal.is_symlink() or store.is_symlink() or store.parent.is_symlink():
            raise ValueError(f"Refusing a symlinked journal backup: {journal}")
        if source.resolve() == journal.resolve() or (journal.exists() and
                (not journal.is_file() or journal.samefile(source))):
            raise ValueError(f"Journal backup needs an independent regular destination: {journal}")
        previous = _read_manifest(journal) if has_chunk_backup(journal) else None
        block = previous["chunk_size"] if previous else CHUNK_SIZE
        old_chunks = set(previous["chunks"]) if previous else set()
        store.mkdir(parents=True, exist_ok=True)

        def publish_chunk(digest, data):
            chunk = store / (digest + ".chunk")
            try:
                info = chunk.lstat()
            except FileNotFoundError:
                info = None
            if info is not None:
                if not stat.S_ISREG(info.st_mode):
                    raise ValueError(f"Invalid journal backup chunk: {chunk}")
                if info.st_size == len(data):
                    if not verify_existing and digest in old_chunks:
                        return
                    # Fully verified orphan chunks can survive an interrupted
                    # upload. Reuse them without transferring their bytes again.
                    with _open_regular(chunk) as cached:
                        if hashlib.file_digest(cached, "sha256").hexdigest() == digest:
                            return
            _write_chunk(chunk, data)

        with _open_regular(source) as handle:
            initial = _file_version(os.fstat(handle.fileno()))
            whole, ids, retained = _inventory(source, handle, initial[2], block, publish_chunk)
            _verify_snapshot(source, handle, initial, whole.digest())
        manifest = {"version": 1, "size": initial[2], "chunk_size": block,
                    "chunks": ids, "sha256": whole.hexdigest()}
        if manifest != previous:
            atomic_write_json(path, manifest)
        # A crash between these operations leaves the verified manifest authoritative.
        journal.unlink(missing_ok=True)
        _cleanup(store, retained)
        return whole.digest()


def retire_chunk_backup(journal, expected):
    """Discard only the committed snapshot whose verified replacement is installed."""
    with journal_lock(journal):
        path = manifest_path(journal)
        if has_chunk_backup(journal):
            if _read_manifest(journal)["sha256"] != expected.hex():
                raise ValueError(f"Journal backup changed before retirement: {journal}")
            path.unlink()
        if path.parent.exists():
            if path.parent.is_symlink() or path.parent.parent.is_symlink():
                raise ValueError(f"Invalid journal backup store: {path.parent}")
            _cleanup(path.parent, set())
            for directory in (path.parent, path.parent.parent):
                try:
                    directory.rmdir()
                except OSError as error:
                    if error.errno not in (errno.ENOENT, errno.ENOTEMPTY, errno.EEXIST):
                        raise
