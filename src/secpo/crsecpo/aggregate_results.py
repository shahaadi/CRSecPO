"""Reconstruct an aggregate JSONL from its ordered, pinned checkpoint results."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re

from .artifact_versions import (_has_stored_members, committed_version, logical_artifact_path, read_version_member,
                                version_fingerprint, version_view_target, VERSION_SUFFIX)
from .json_io import (_canonical_json, _journal_read_lock, _open_jsonl, _verified_reader, has_chunked_journal, jsonl_objects)

REFERENCE_NAME = "results.refs.json"
SCHEMA = "crsecpo-aggregate-results-v1"


def read_reference(directory, version):
    """Read the manifest-pinned descriptor from a flat or versioned publication."""
    # A stopped mirror update can leave the opposing representation alongside
    # the active one. Only the published manifest selects the results format.
    root = directory if version is None else version
    manifest = root / "aggregate_manifest.json"
    if not manifest.is_file():
        if (root / REFERENCE_NAME).is_file():
            raise ValueError("aggregate results reference has no published manifest")
        return None
    record = json.loads(manifest.read_bytes())
    if not isinstance(record, dict):
        raise ValueError("invalid aggregate manifest")
    if "results_reference_sha256" not in record:
        return None
    if version is None:
        payload = (root / REFERENCE_NAME).read_bytes()
    else:
        payload = read_version_member(version, REFERENCE_NAME, [REFERENCE_NAME, "summary.json", manifest.name])
    descriptor = json.loads(payload)
    if not isinstance(descriptor, dict):
        raise ValueError("invalid aggregate results reference")
    checksum = hashlib.sha256(_canonical_json(descriptor).encode("utf-8")).hexdigest()
    if checksum != record["results_reference_sha256"]:
        raise ValueError("aggregate results reference differs from its manifest")
    return descriptor


def _valid_digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _source_path(directory, relative):
    if (not isinstance(relative, str) or not relative or "\\" in relative or "\0" in relative
            or Path(relative).is_absolute() or os.path.normpath(relative) != relative):
        raise ValueError("aggregate source must be a normalized relative results path")
    path = Path(os.path.normpath(directory / relative))
    # The sweep shares its base checkpoint between prompt variants of the same seed.
    variant = re.fullmatch(r"v[0-9]+_([0-9]+)", directory.parent.name)
    shared = (directory.parent.parent / f"base_{variant[1]}" / "eval/base/results.jsonl"
              if variant else None)
    if variant and directory.name == "aggregate" and path != shared:
        if path.parent.parent != directory.parent / "eval" or path.parent.name.startswith("."):
            raise ValueError(f"aggregate source is outside its checkpoint directories: {relative}")
    if (path.name != "results.jsonl" or path.parent == directory.parent or path.is_relative_to(directory)
            or (not path.is_relative_to(directory.parent) and path != shared)
            or path.parent.resolve() != path.parent
            or any(part.endswith(".crsecpo-versions") for part in path.parts)):
        raise ValueError(f"aggregate source is outside its checkpoint directories: {relative}")
    if any(os.path.lexists(path.parent / name) for name in ("aggregate_manifest.json", REFERENCE_NAME)):
        raise ValueError(f"aggregate source must be an individual evaluation: {relative}")
    return path


def _sources(reference, directory):
    if (not isinstance(reference, dict) or set(reference) != {"schema_version", "sources", "results_sha256"}
            or reference["schema_version"] != SCHEMA or not _valid_digest(reference["results_sha256"])
            or not isinstance(reference["sources"], list) or not reference["sources"]):
        raise ValueError("invalid aggregate results reference")
    paths = set()
    for entry in reference["sources"]:
        if (not isinstance(entry, dict) or set(entry) != {"path", "sha256", "canonical"}
                or not _valid_digest(entry["sha256"]) or type(entry["canonical"]) is not bool):
            raise ValueError("invalid aggregate source entry")
        path = _source_path(directory, entry["path"])
        if path in paths:
            raise ValueError(f"duplicate aggregate result source: {path}")
        paths.add(path)
        yield path, entry


def validate_reference_paths(reference, directory):
    # Recheck path confinement even when the caller already verified the pinned content.
    for _ in _sources(reference, directory):
        pass


def build_reference(aggregate_dir, sources, *, results_sha256):
    """Use (path, raw hash[, canonical hash]) for each verified input, in output order."""
    directory = Path(aggregate_dir).resolve()
    entries = []
    for source in sources:
        if len(source) not in (2, 3) or (len(source) == 3 and not _valid_digest(source[2])):
            raise ValueError("expected checkpoint results path and SHA-256 pins")
        path = Path(source[0])
        relative = os.path.relpath(path.parent.resolve() / path.name, directory)
        entries.append({"path": relative, "sha256": source[1], "canonical": len(source) == 3 and source[1] == source[2]})
    reference = {"schema_version": SCHEMA, "sources": entries, "results_sha256": results_sha256}
    validate_reference_paths(reference, directory)
    return reference


@contextmanager
def _checkpoint_stream(path, raw_hash, version, expected_summary=None):
    """Pin an individual report and verify its committed version after a full read."""
    if path.is_symlink() and (version is None or os.readlink(path) != version_view_target(path, path, path.name)):
        raise ValueError(f"unexpected aggregate source link: {path}")
    member = path if version is None else version / path.name
    if not member.is_file() or member.is_symlink():
        raise ValueError(f"missing or redirected aggregate source: {member}")
    with member.open("rb") as handle:
        yield member, handle
    if version is not None:
        summary = version / "summary.json"
        if summary.is_symlink() or not summary.is_file():
            raise ValueError(f"missing or redirected checkpoint summary: {summary}")
        with summary.open("rb") as handle:
            summary_hash = hashlib.file_digest(handle, "sha256").digest()
        if expected_summary is not None and summary_hash != expected_summary:
            raise ValueError("summary differs from the committed publication")
        fingerprint = version_fingerprint({"results.jsonl": raw_hash.digest(), "summary.json": summary_hash})
        if fingerprint != version.name.split("-", 1)[0]:
            raise ValueError(f"corrupt committed artifact version: {version}")


def _hashed_lines(handle, raw_hash):
    for line in handle:
        raw_hash.update(line)
        yield line


def checkpoint_result_rows(path, raw_hash, *, allow_fallback=False, expected_summary=None):
    """Stream an individual report, or defer special standalone inputs to the general reader."""
    version = committed_version(path)
    if allow_fallback:
        directory = version or path.parent
        member = directory / path.name
        if (path.name != "results.jsonl" or not member.is_file() or member.is_symlink()
                or (path.is_symlink() and os.readlink(path) != version_view_target(path, path, path.name))
                or (directory / "aggregate_manifest.json").is_file() or (directory / REFERENCE_NAME).is_file()
                or has_chunked_journal(member)):
            return None

    def rows():
        with _checkpoint_stream(path, raw_hash, version, expected_summary) as (member, handle):
            yield from jsonl_objects(_hashed_lines(handle, raw_hash), member)

    return rows()


def _selected_result(path):
    path = logical_artifact_path(path)
    if path.parent.parent.name == path.name + VERSION_SUFFIX:
        version = path.parent
        path = version.parent.parent / path.name
    else:
        version = committed_version(path)
    return path, version, read_reference(path.parent, version)


@contextmanager
def _stored_result_stream(path, version, raw_hash):
    """Verify the selected full publication using the exact result bytes consumed."""
    member = (version / path.name) if version is not None else path
    if version is not None:
        others = ["summary.json"]
        if (version / "aggregate_manifest.json").is_file():
            others.append("aggregate_manifest.json")
        if not _has_stored_members(version, [path.name, *others]):
            raise ValueError(f"corrupt committed artifact version: {version}")
    with _journal_read_lock(member), _open_jsonl(member) as stream:
        yield stream
    if version is not None:
        hashes = {path.name: raw_hash.digest()}
        for name in others:
            with (version / name).open("rb") as handle:
                hashes[name] = hashlib.file_digest(handle, "sha256").digest()
        if version_fingerprint(hashes) != version.name.split("-", 1)[0]:
            raise ValueError(f"corrupt committed artifact version: {version}")


def fallback_result_rows(path, raw_hash):
    """Stream archived, descriptor-backed and historical results through the same integrity checks."""
    path, version, descriptor = _selected_result(path)
    if descriptor is None:
        source = _stored_result_stream(path, version, raw_hash)
    else:
        source = _verified_reader(lambda write: verify_reference(descriptor, path.parent, write=write))
    with source as handle:
        yield from jsonl_objects(_hashed_lines(handle, raw_hash), path)


def copy_result_bytes(path, destination=None):
    """Hash a verified full or referenced result, optionally streaming it into a staged output."""
    path, version, descriptor = _selected_result(path)
    if descriptor is not None:
        return verify_reference(descriptor, path.parent, write=destination.write if destination is not None else None)
    raw_hash = hashlib.sha256()
    with _stored_result_stream(path, version, raw_hash) as source:
        while chunk := source.read(1024 * 1024):
            raw_hash.update(chunk)
            if destination is not None:
                destination.write(chunk)
    return raw_hash.hexdigest()


def verify_reference(reference, aggregate_dir, *, write=None, on_source_verified=None):
    """Verify the stream, then report physical source paths, raw digests and pre-read file stats.

    A writer must stage bytes until this returns successfully.
    """
    directory = Path(aggregate_dir).resolve()
    sources = list(_sources(reference, directory))
    aggregate = hashlib.sha256()
    verified_sources = []

    def emit(data):
        aggregate.update(data)
        if write is not None:
            write(data)

    for path, entry in sources:
        raw_hash = hashlib.sha256()
        with _checkpoint_stream(path, raw_hash, committed_version(path)) as (member, handle):
            if on_source_verified is not None:
                initial_stat = os.fstat(handle.fileno())
            if entry["canonical"]:
                while chunk := handle.read(1024 * 1024):
                    raw_hash.update(chunk)
                    emit(chunk)
            else:
                for row in jsonl_objects(_hashed_lines(handle, raw_hash), member):
                    emit(_canonical_json(row).encode("utf-8") + b"\n")
        if raw_hash.hexdigest() != entry["sha256"]:
            raise ValueError(f"checkpoint results changed since aggregation: {path}")
        if on_source_verified is not None:
            verified_sources.append((member, raw_hash.digest(), initial_stat))
    if aggregate.hexdigest() != reference["results_sha256"]:
        raise ValueError("reconstructed aggregate results do not match their SHA-256")
    for source in verified_sources:
        on_source_verified(*source)
    return aggregate.hexdigest()
