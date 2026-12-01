"""Publish and verify the pair and outcome files as one collection result."""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any

from .artifact_versions import (VERSION_SUFFIX, _has_stored_members, committed_version, copy_version_member,
                                discard_interrupted_staging, has_regular_members, is_version_view, version_fingerprint, version_root,
                                logical_artifact_path, publish_version, version_view_target)
from .prompts import digest
from .json_io import (atomic_write_json, atomic_write_jsonl, copy_jsonl_bytes, encode_jsonl_row, has_chunked_journal,
                      logical_jsonl_sha256, read_jsonl_bytes, sha256)

EXPORT_SCHEMA = "crsecpo-collection-exports-v1"


def collection_manifest_path(pairs_path):
    return pairs_path.with_name(pairs_path.name + ".collection.json")


def export_record_path(pairs_path):
    return pairs_path.with_name(pairs_path.name + ".exports.json")


def export_reference_path(outcomes_path):
    return outcomes_path.with_name(outcomes_path.name + ".exports-ref.json")


def export_reservation_path(path):
    return path.with_name(path.name + ".exports-reservation.json")


def validate_data_path(path):
    path = Path(path)
    for candidate in (path, logical_artifact_path(path)):
        name = candidate.name.casefold()
        if (name.endswith((".exports.json", ".exports-ref.json",
                                     ".exports-reservation.json", ".collection.json", ".lock"))
                or _is_journal_backup(name)
                or any(part.casefold().endswith(VERSION_SUFFIX) for part in candidate.parts)):
            raise ValueError(f"data path uses a reserved metadata filename: {candidate}")


def _is_journal_backup(name):
    _, marker, digest = name.rpartition(".interrupted-")
    return bool(marker and len(digest) == 64 and all(char in "0123456789abcdef" for char in digest))


def export_lock_path(pairs_path):
    return pairs_path.with_name(pairs_path.name + ".exports.lock")


@contextmanager
def lock_data_paths(*paths):
    with ExitStack() as locks:
        locked = set()
        for lock_path in sorted({export_lock_path(path) for path in paths}):
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            lock = locks.enter_context(lock_path.open("a"))
            stat = os.fstat(lock.fileno())
            inode = (stat.st_dev, stat.st_ino)
            if inode in locked:
                raise ValueError("pair and outcomes paths must use distinct files")
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ValueError(f"another writer is using export lock {lock_path}") from error
            locked.add(inode)
        yield


def _reciprocal_reservation(path, reservation):
    counterpart = logical_artifact_path(path.parent / reservation["counterpart"])
    reverse = export_reservation_path(counterpart)
    if not reverse.exists():
        return False
    actual = json.loads(reverse.read_text(encoding="utf-8"))
    required_role = {"pair": "outcomes", "outcomes": "pair"}[reservation["role"]]
    if actual["role"] != required_role:
        return False
    back = export_reservation_path(logical_artifact_path(counterpart.parent / actual["counterpart"]))
    marker = export_reservation_path(path)
    return back.exists() and back.samefile(marker)


def _reservation(path):
    marker = export_reservation_path(path)
    return json.loads(marker.read_text(encoding="utf-8")) if marker.exists() else {}


def _has_paired_binding(path, reservation):
    return (collection_manifest_path(path).exists() or export_record_path(path).exists()
            or export_reference_path(path).exists()
            or (reservation.get("role") in {"pair", "outcomes"}
                and _reciprocal_reservation(path, reservation)))


def validate_journal_destination(path):
    """Check the journal role while the caller holds the shared path lock."""
    validate_data_path(path)
    current = _reservation(path)
    if current.get("role") == "standalone" or is_version_view(path) or _has_paired_binding(path, current):
        raise ValueError(f"journal path belongs to an export: {path}")


def is_claimed_journal(path):
    return _reservation(path).get("role") == "journal"


def claim_journal_destination(path):
    validate_journal_destination(path)
    if not is_claimed_journal(path):
        atomic_write_json(export_reservation_path(path), {"role": "journal"})


def _reject_journal_export(path, reservation):
    if reservation.get("role") == "journal":
        raise ValueError(f"export path belongs to a journal: {path}")
    # Older journals have no reservation marker. Recognize their first saved
    # request without loading the whole journal on every export.
    if path.is_file():
        with path.open("rb") as handle:
            first = next((line for line in handle if line.strip()), b"")
        try:
            attempt = json.loads(first)
        except (ValueError, UnicodeError):
            return
        if (isinstance(attempt, dict) and isinstance(attempt.get("request"), dict)
                and isinstance(attempt.get("request_id"), str) and attempt.get("status") in ("ok", "error")):
            raise ValueError(f"export path belongs to a journal: {path}")


def validate_run_artifact_destination(path):
    """Protect collection and journal paths from other versioned publishers."""
    validate_data_path(path)
    current = _reservation(path)
    _reject_journal_export(path, current)
    if current.get("role") == "standalone" or _has_paired_binding(path, current):
        raise ValueError(f"run artifact path belongs to a collection: {path}")


def _reserve_collection_exports(pairs_path, outcomes_path, *, manifest_hash=None, publish_manifest=None):
    record_path = export_record_path(pairs_path)
    reference_path = export_reference_path(outcomes_path)
    files = {role: os.path.relpath(path, record_path.parent)
             for role, path in (("pairs", pairs_path), ("outcomes", outcomes_path))}
    reference = {"completion": os.path.relpath(record_path, reference_path.parent)}

    if (export_reference_path(pairs_path).exists() or export_record_path(outcomes_path).exists()
            or collection_manifest_path(outcomes_path).exists()):
        raise ValueError("pair and outcomes paths cannot switch export roles")
    if record_path.exists():
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if record.get("schema_version") != EXPORT_SCHEMA or record.get("files") != files:
            raise ValueError(f"pair path belongs to another collection: {pairs_path}")
        if "manifest_sha256" in record and record["manifest_sha256"] != manifest_hash:
            raise ValueError(f"collection manifest does not match the export record: {pairs_path}")
    if reference_path.exists() and json.loads(reference_path.read_text(encoding="utf-8")) != reference:
        raise ValueError(f"outcomes path belongs to another collection: {outcomes_path}")

    reservations = (
        ("pair", pairs_path, outcomes_path),
        ("outcomes", outcomes_path, pairs_path),
    )
    pending = []
    for role, path, other in reservations:
        marker = export_reservation_path(path)
        expected = {"role": role, "counterpart": os.path.relpath(other, path.parent)}
        if manifest_hash is not None:
            expected.update(owner="cli", manifest_sha256=manifest_hash)
        current = _reservation(path)
        _reject_journal_export(path, current)
        member = "pairs.jsonl" if role == "pair" else "outcomes.jsonl"
        if is_version_view(path) and os.readlink(path) != version_view_target(pairs_path, path, member):
            raise ValueError(f"export path belongs to another publication: {path}")
        if current:
            if current == expected:
                continue
            if current.get("role") == "standalone":
                raise ValueError(f"paired export would overwrite a standalone export: {path}")
            if _reciprocal_reservation(path, current):
                legacy = (manifest_hash is not None and "manifest_sha256" not in current
                          and current.get("owner", "cli") == "cli"
                          and all(current.get(key) == expected[key] for key in ("role", "counterpart")))
                if not legacy:
                    raise ValueError(f"{role} path belongs to another collection: {path}")
        pending.append((marker, expected))

    # A lone marker is provisional. The reservation commits when both endpoints
    # name each other, before either public sidecar or data file is published.
    for marker, expected in pending:
        atomic_write_json(marker, expected)
    if publish_manifest is not None:
        publish_manifest()
    if not record_path.exists():
        atomic_write_json(record_path, _completion_record(files, None, manifest_hash))
    if not reference_path.exists():
        atomic_write_json(reference_path, reference)
    return files


def _completion_record(files, hashes, manifest_hash):
    record = {"schema_version": EXPORT_SCHEMA, "files": files, "sha256": hashes}
    if manifest_hash is not None:
        record["manifest_sha256"] = manifest_hash
    return record


def _canonical_export_paths(pairs_path, outcomes_path):
    validate_data_path(pairs_path)
    validate_data_path(outcomes_path)
    pairs_path, outcomes_path = map(logical_artifact_path, (pairs_path, outcomes_path))
    if pairs_path == outcomes_path:
        raise ValueError("pair and outcomes paths must use distinct files")
    return pairs_path, outcomes_path


def reserve_collection_exports(pairs_path, outcomes_path, *, prepare_manifest):
    """Check both destinations before letting the CLI publish its manifest."""
    pairs_path, outcomes_path = _canonical_export_paths(pairs_path, outcomes_path)
    with lock_data_paths(pairs_path, outcomes_path):
        for path in (pairs_path, outcomes_path):
            if path.with_name(path.name + ".gz").is_file():
                raise ValueError(f"Collection is archived; use a new export destination: {path}")
        manifest, publish_manifest = prepare_manifest()
        _reserve_collection_exports(pairs_path, outcomes_path, manifest_hash=digest(manifest),
                                    publish_manifest=publish_manifest)
        return manifest


def write_standalone_export(rows, path, *, verify_source=None, return_sha256=False):
    validate_data_path(path)
    path = logical_artifact_path(path)
    with lock_data_paths(path):
        current = _reservation(path)
        _reject_journal_export(path, current)
        if is_version_view(path) or _has_paired_binding(path, current):
            raise ValueError(f"standalone export would overwrite a paired collection: {path}")
        if current.get("role") != "standalone":
            atomic_write_json(export_reservation_path(path), {"role": "standalone"})
        return atomic_write_jsonl(rows, path, before_replace=verify_source, return_sha256=return_sha256)


def _record_bytes(record):
    # Match atomic_write_json's UTF-8 encoding for the version fingerprint.
    return (json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


@dataclass
class _JSONLPrefix:
    source: Path
    size: int
    row_count: int
    checksum: Any
    complete: bool

    def stage(self, rows, destination):
        copy_version_member(self.source, destination)
        checksum = self.checksum.copy()
        if not self.complete:
            # Keep independent bytes, including on filesystems without reflinks.
            # Publication hashes the complete staged file against this digest.
            with destination.open("r+b") as handle:
                handle.seek(self.size)
                handle.truncate()
                for index in range(self.row_count, len(rows)):
                    line = encode_jsonl_row(rows[index])
                    handle.write(line)
                    checksum.update(line)
        return checksum.hexdigest()


def _matching_jsonl(path, rows):
    if not isinstance(rows, (list, tuple)):
        return None  # Do not consume one-shot iterables before staging.
    checksum = hashlib.sha256()
    size = 0
    with path.open("rb") as stored:
        for index, row in enumerate(rows):
            line = encode_jsonl_row(row)
            if stored.read(len(line)) != line:
                break
            size += len(line)
            checksum.update(line)
        else:
            index = len(rows)
            if not stored.read(1):
                return _JSONLPrefix(path, size, index, checksum, True)
        # Copying a long verified prefix avoids encoding the same rows twice.
        # Early differences and small files are cheaper to write from scratch.
        if size >= 1024 * 1024 and size >= os.fstat(stored.fileno()).st_size // 2:
            return _JSONLPrefix(path, size, index, checksum, False)
    return None


def _matching_collection(anchor, views, members, files, manifest_hash):
    """Identify independently reusable JSONL members, or an entire verified generation."""
    version = committed_version(anchor)
    if (version is None or not has_regular_members(version, views.values()) or
            any(not path.is_symlink() or os.readlink(path) != version_view_target(anchor, path, name)
                for path, name in views.items())):
        return False, {}
    matches = {}
    try:
        for role, rows in members:
            path = version / (role + ".jsonl")
            match = _matching_jsonl(path, rows)
            if match is not None:
                matches[role] = match
        if len(matches) != len(members) or any(not match.complete for match in matches.values()):
            return False, matches
        hashes = {role: match.checksum.hexdigest() for role, match in matches.items()}
        expected = _record_bytes(_completion_record(files, hashes, manifest_hash))
        if (version / "record.json").read_bytes() != expected:
            return False, matches
    except (FileNotFoundError, NotADirectoryError, IsADirectoryError):
        return False, {}
    digests = {role + ".jsonl": bytes.fromhex(value) for role, value in hashes.items()}
    digests["record.json"] = hashlib.sha256(expected).digest()
    return version_fingerprint(digests) == version.name.split("-", 1)[0], matches


def write_collection_exports(pairs, outcomes, pairs_path, outcomes_path, *, manifest=None, verify_source=None):
    pairs_path, outcomes_path = _canonical_export_paths(pairs_path, outcomes_path)
    record_path = export_record_path(pairs_path)
    with lock_data_paths(pairs_path, outcomes_path):
        for path in (pairs_path, outcomes_path):
            if path.with_name(path.name + ".gz").is_file():
                raise ValueError(f"Collection is archived; use a new export destination: {path}")
        manifest_file = collection_manifest_path(pairs_path)
        if manifest is None and manifest_file.exists():
            raise ValueError(f"pair path belongs to a CLI collection: {pairs_path}")
        if manifest is not None and (not manifest_file.exists()
                or json.loads(manifest_file.read_text(encoding="utf-8")) != manifest):
            raise ValueError(f"collection manifest changed before publishing: {manifest_file}")
        manifest_hash = digest(manifest) if manifest is not None else None
        files = _reserve_collection_exports(pairs_path, outcomes_path, manifest_hash=manifest_hash)
        views = {pairs_path: "pairs.jsonl", outcomes_path: "outcomes.jsonl", record_path: "record.json"}

        members = (("pairs", pairs), ("outcomes", outcomes))
        unchanged, matches = _matching_collection(pairs_path, views, members, files, manifest_hash)

        def write_files(stage):
            hashes = {}
            for role, rows in members:
                destination = stage / (role + ".jsonl")
                if role in matches:
                    hashes[role] = matches[role].stage(rows, destination)
                else:
                    hashes[role] = atomic_write_jsonl(rows, destination, return_sha256=True)
            record = _completion_record(files, hashes, manifest_hash)
            atomic_write_json(stage / "record.json", record)
            return {**{role + ".jsonl": value for role, value in hashes.items()},
                    "record.json": hashlib.sha256(_record_bytes(record)).hexdigest()}

        def verify_legacy(stage):
            legacy = json.loads((stage / "record.json").read_text(encoding="utf-8"))
            hashes = {role: sha256(stage / f"{role}.jsonl") for role in ("pairs", "outcomes")}
            if (legacy.get("schema_version") != EXPORT_SCHEMA or legacy.get("files") != files
                    or legacy.get("sha256") != hashes
                    or legacy.get("manifest_sha256", manifest_hash) != manifest_hash):
                raise ValueError("legacy collection changed or failed verification during migration")

        def check():
            if verify_source is not None:
                verify_source()
            if manifest is not None and json.loads(manifest_file.read_text(encoding="utf-8")) != manifest:
                raise ValueError(f"collection manifest changed before publishing: {manifest_file}")

        if unchanged:
            discard_interrupted_staging(version_root(pairs_path), views.values())
            check()
            return
        publish_version(pairs_path, views, write_files, legacy=verify_legacy, verify_source=check)


def collection_input_path(path):
    """Resolve an explicit managed gzip filename to its provenance-bound logical path."""
    path = logical_artifact_path(path)
    if path.name.endswith(".jsonl.gz"):
        logical = path.with_suffix("")
        if (export_record_path(logical).is_file() or export_reference_path(logical).is_file()
                or collection_manifest_path(logical).is_file()
                or (logical.name == "train_pairs.jsonl" and (logical.parent / "selection_manifest.json").is_file())):
            return logical
    return path


def _paired_export_binding(path, role, watch=lambda *paths: None):
    """Pin both exports and their checksums to a single completion record."""
    record_path = export_record_path(path)
    reference_path = export_reference_path(path)
    if role == "pairs" and not record_path.exists():
        raise ValueError("path is reserved for outcomes")
    if role == "outcomes" and not reference_path.exists():
        raise ValueError("path is reserved for pairs")
    if role == "outcomes":
        reference = json.loads(reference_path.read_text(encoding="utf-8"))
        record_path = reference_path.parent / reference["completion"]
    record_path = record_path.parent.resolve() / record_path.name
    suffix = ".exports.json"
    if not record_path.name.endswith(suffix):
        raise ValueError("invalid collection export record path")
    anchor = record_path.with_name(record_path.name.removesuffix(suffix))
    version = committed_version(anchor)
    record_file = version / "record.json" if version is not None else record_path
    watch(anchor, record_path, record_file)
    if version is not None and not _has_stored_members(version, ("pairs.jsonl", "outcomes.jsonl", "record.json")):
        raise ValueError("corrupt committed artifact version")
    record_bytes = record_file.read_bytes()
    record = json.loads(record_bytes.decode("utf-8"))
    files = {name: logical_artifact_path(record_path.parent / record["files"][name])
             for name in ("pairs", "outcomes")}
    if (record["schema_version"] != EXPORT_SCHEMA or
            record_path != export_record_path(files["pairs"]) or files[role] != path):
        raise ValueError("invalid collection export binding")
    counterpart = export_reference_path(files["outcomes"])
    expected = os.path.relpath(record_path, counterpart.parent)
    watch(counterpart)
    if json.loads(counterpart.read_text(encoding="utf-8")).get("completion") != expected:
        raise ValueError("invalid outcomes export reference")
    if "manifest_sha256" in record:
        manifest_file = collection_manifest_path(files["pairs"])
        watch(manifest_file)
        if digest(json.loads(manifest_file.read_text(encoding="utf-8"))) != record["manifest_sha256"]:
            raise ValueError("collection manifest does not match the export record")
    hashes = record["sha256"]
    if hashes is None:
        raise ValueError("collection exports have not completed")
    if version is not None:
        if set(hashes) != {"pairs", "outcomes"}:
            raise ValueError("invalid collection member hashes")
        digests = {role + ".jsonl": bytes.fromhex(value) for role, value in hashes.items()}
        digests["record.json"] = hashlib.sha256(record_bytes).digest()
        if version_fingerprint(digests) != version.name.split("-", 1)[0]:
            raise ValueError("corrupt committed artifact version")
    return files, hashes, version


def collection_export_hashes(pairs_path, outcomes_path):
    """Verify the complete pair and outcome under the caller's export locks."""
    pairs_path = collection_input_path(pairs_path)
    try:
        files, hashes, version = _paired_export_binding(pairs_path, "pairs")
        if files["outcomes"] != collection_input_path(outcomes_path):
            raise ValueError("invalid outcomes export binding")
        for role, path in files.items():
            member = version / f"{role}.jsonl" if version is not None else path
            if logical_jsonl_sha256(member) != hashes[role]:
                raise ValueError("collection exports do not match their completion record")
    except (OSError, EOFError, ValueError, KeyError, TypeError) as error:
        raise ValueError(f"Cannot archive collection at {pairs_path}: {error}. Resume collection.") from error
    return {role: bytes.fromhex(hashes[role]) for role in files}


def read_collection_export(path, role):
    """Return bytes verified against the shared record, or read a standalone input."""
    return _read_collection_export(path, role, hash_only=False)


def collection_export_sha256(path, role):
    """Verify the same source as read_collection_export and stream its digest."""
    return _read_collection_export(path, role, hash_only=True)


def _read_collection_export(path, role, *, hash_only, open_member=None, watch=lambda *paths: None, other_digest=logical_jsonl_sha256):
    path = collection_input_path(path)
    watch(path, export_record_path(path), export_reference_path(path), export_reservation_path(path), collection_manifest_path(path))
    def read(member, *, raw_gzip=False):
        if open_member is not None:
            return open_member(member, raw_gzip)
        if hash_only:
            return sha256(member) if raw_gzip else logical_jsonl_sha256(member)
        return member.read_bytes() if raw_gzip else read_jsonl_bytes(member)

    # Writers claim paths before replacing their data. Open the payload first:
    # bytes from a managed publish can never pass a prior standalone check.
    payload, missing = None, None
    version_view = is_version_view(path)
    if not version_view:
        try:
            payload = read(path, raw_gzip=path.suffix == ".gz")
        except (OSError, EOFError) as error:
            missing = error
    record_path = export_record_path(path)
    reference_path = export_reference_path(path)
    if not record_path.exists() and not reference_path.exists():
        reservation = _reservation(path)
        if reservation.get("role") == "journal":
            raise ValueError(f"Path belongs to a journal: {path}")
        if version_view or reservation.get("role") in {"pair", "outcomes"} or collection_manifest_path(path).exists():
            raise ValueError(f"Collection export at {path} is incomplete. Resume collection.")
        if missing is not None:
            raise missing
        return payload

    try:
        files, hashes, version = _paired_export_binding(path, role, watch)
        other_role = "outcomes" if role == "pairs" else "pairs"
        if version is not None:
            payload = read(version / f"{role}.jsonl")
            other_path = version / f"{other_role}.jsonl"
        else:
            if missing is not None:
                raise missing
            if payload is None:
                raise ValueError("collection export has no committed generation")
            other_path = files[other_role]
        actual = payload if hash_only else hashlib.sha256(payload).hexdigest()
        if actual != hashes[role] or other_digest(other_path) != hashes[other_role]:
            raise ValueError("collection exports do not match their completion record")
    except (OSError, EOFError, ValueError, KeyError, TypeError) as error:
        raise ValueError(f"Cannot use collection {role} at {path}: {error}. Resume collection.") from error
    return payload


@contextmanager
def verified_collection_file(path, role):
    """Yield seekable verified bytes and their digest, binding the source throughout use."""
    snapshots, archived = {}, {}
    def identity(path):
        try:
            item = path.stat()
        except FileNotFoundError:
            return None
        return item.st_dev, item.st_ino, item.st_size, item.st_mtime_ns, item.st_ctime_ns

    def watch(*paths):
        for item in paths:
            if item not in snapshots:
                snapshots[item] = identity(item)

    def logical_archive(member):
        return not member.is_file() or has_chunked_journal(member) or member.name == "results.jsonl"

    def gzip_stamp(member):
        # A plain gzip has no external dependencies. Reference and chunk archives
        # still need their complete logical digest rechecked at publication.
        if member.name != "results.jsonl" and not member.is_file() and not has_chunked_journal(member):
            return identity(member.with_name(member.name + ".gz"))
        return None

    def check():
        if any(identity(item) != before for item, before in snapshots.items()):
            raise ValueError(f"collection input changed during preparation: {path}")
        for item, (expected, before) in archived.items():
            if before is not None and gzip_stamp(item) == before:
                continue
            if logical_jsonl_sha256(item) != expected:
                raise ValueError(f"collection input changed during preparation: {path}")

    watch(Path(path))
    with ExitStack() as stack:
        handle = None
        def open_member(member, raw_gzip):
            nonlocal handle
            watch(member)
            if not raw_gzip and logical_archive(member):
                handle = stack.enter_context(tempfile.TemporaryFile("w+b"))
                before = gzip_stamp(member)
                checksum = copy_jsonl_bytes(member, handle, return_sha256=True)
                archived[member] = checksum, before
            else:
                handle = stack.enter_context(member.open("rb"))
                checksum = hashlib.file_digest(handle, "sha256").hexdigest()
            handle.seek(0)
            return checksum

        def other_digest(member):
            watch(member)
            is_archive = logical_archive(member)
            before = gzip_stamp(member) if is_archive else None
            checksum = logical_jsonl_sha256(member)
            if is_archive:
                archived[member] = checksum, before
            return checksum

        checksum = _read_collection_export(path, role, hash_only=True, open_member=open_member,
                                           watch=watch, other_digest=other_digest)
        if any(identity(item) != before for item, before in snapshots.items()):
            raise ValueError(f"collection input changed during preparation: {path}")
        yield handle, checksum
        check()
