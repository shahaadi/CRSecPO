"""Verify a flattened sweep aggregate and retire superseded mirror files."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil

from .aggregate_results import REFERENCE_NAME, read_reference, verify_reference
from .artifact_versions import committed_version, version_fingerprint
from .json_io import sha256, stage_file


def _check_copy(source, destination):
    checksum = sha256(source)
    if destination.is_symlink() or not destination.is_file() or checksum != sha256(destination):
        raise ValueError(f"Aggregate mirror differs from its publication: {destination}")
    return checksum


def _verified_aggregate(local, mirror, *, on_source_verified=None):
    """Return the active results filename and its verified logical payload digest."""
    if mirror.is_symlink():
        raise ValueError(f"Aggregate mirror is a symlink: {mirror}")
    version = committed_version(local / "results.jsonl")
    source = version or local
    for name in ("summary.json", "aggregate_manifest.json"):
        _check_copy(source / name, mirror / name)
    reference = read_reference(local, version)
    if reference is not None:
        _check_copy(source / REFERENCE_NAME, mirror / REFERENCE_NAME)
        return REFERENCE_NAME, verify_reference(reference, mirror, on_source_verified=on_source_verified)
    return "results.jsonl", _check_copy(source / "results.jsonl", mirror / "results.jsonl")


def full_fallback_hashes(generation, current, compact_hash):
    """Identify an intact full publication with distinct rows or report."""
    names = ("results.jsonl", "summary.json", "aggregate_manifest.json")
    if any((generation / name).is_symlink() or not (generation / name).is_file() for name in names):
        return None
    hashes = {name: bytes.fromhex(sha256(generation / name)) for name in names}
    if version_fingerprint(hashes) != generation.name.split("-", 1)[0]:
        return None
    if hashes["results.jsonl"].hex() == compact_hash:
        manifest = json.loads((current / "aggregate_manifest.json").read_bytes())
        manifest.pop("results_reference_sha256", None)
        if (json.loads((generation / "aggregate_manifest.json").read_bytes()) == manifest
                and hashes["summary.json"].hex() == sha256(current / "summary.json")):
            return None
    return hashes


def _save_full_fallback(current, mirror, compact_hash):
    # A finalized run has at most one fallback. Reaggregation of a restored
    # run can leave newer generations alongside the previous storage receipt.
    generations = sorted(
        (p for p in current.parent.iterdir() if p != current and not p.is_symlink()
         and re.fullmatch(r"[0-9a-f]{64}(?:-[0-9a-f]{32})?", p.name)),
        key=lambda p: (p.stat().st_mtime_ns, p.name), reverse=True)
    for generation in generations:
        hashes = full_fallback_hashes(generation, current, compact_hash)
        if hashes is None:
            continue
        row_hash = hashes["results.jsonl"].hex()
        # The row path is also used when regular rsync leaves a superseded file.
        # Keep the exact former report and manifest with the matching row digest.
        for name, digest in hashes.items():
            saved_name = (f"results.{row_hash}.superseded.jsonl" if name == "results.jsonl" else
                          f"{row_hash}.{generation.name.split('-', 1)[0]}.{name}")
            saved = mirror / saved_name
            expected = digest.hex()
            if os.path.lexists(saved):
                if saved.is_symlink() or not saved.is_file() or sha256(saved) != expected:
                    raise ValueError(f"Conflicting historical aggregate file: {saved}")
            else:
                with stage_file(saved) as staged:
                    shutil.copyfile(generation / name, staged)
                    if sha256(staged) != expected:
                        raise ValueError(f"Historical aggregate changed during eviction: {generation}")
        break


def verify_aggregate_for_eviction(local_run, mirror_run, *, on_source_verified=None):
    local, mirror = (Path(run) / "aggregate" for run in (local_run, mirror_run))
    version = committed_version(local / "results.jsonl")
    current = version or local
    manifest = current / "aggregate_manifest.json"
    if not (current / REFERENCE_NAME).is_file():
        if not manifest.is_file() or "results_reference_sha256" not in json.loads(manifest.read_bytes()):
            return
    # The shared base belongs to a sibling run, outside the normal eviction walk.
    active, checksum = _verified_aggregate(local, mirror, on_source_verified=on_source_verified)
    if version is not None and active == REFERENCE_NAME:
        _save_full_fallback(version, mirror, checksum)


def reconcile_aggregate_mirror(local_run, mirror_run):
    """Clean up a representation left by a successful non-deleting rsync."""
    local, mirror = (Path(root) / "aggregate" for root in (local_run, mirror_run))
    if not all(os.path.lexists(mirror / name) for name in ("results.jsonl", REFERENCE_NAME)):
        return
    if not (local / "aggregate_manifest.json").is_file():
        return
    active, checksum = _verified_aggregate(local, mirror)
    stale = mirror / ("results.jsonl" if active == REFERENCE_NAME else REFERENCE_NAME)
    retire_superseded_result(stale, checksum)


def retire_superseded_result(stale, checksum):
    """Remove a duplicate, preserving any distinct full result under its digest."""
    if stale.is_symlink() or not stale.is_file():
        raise ValueError(f"Unexpected superseded aggregate file: {stale}")
    if stale.name == "results.jsonl":
        old_checksum = sha256(stale)
        if old_checksum != checksum:
            # A regrade can make the previous full result impossible to reconstruct.
            saved = stale.parent / f"results.{old_checksum}.superseded.jsonl"
            if not os.path.lexists(saved):
                stale.rename(saved)
            else:
                _check_copy(stale, saved)
                stale.unlink()
            return saved
    stale.unlink()
    return None
