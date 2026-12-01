"""Checkpoint retention and lossless archival for completed prompt sweeps."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

from .artifact_versions import (VERSION_SUFFIX, _fingerprint, committed_version, is_version_view,
                                version_view_target)
from .collection_exports import lock_data_paths, read_collection_export
from .eval_archive import reference_archive_sha256, write_reference_archive
from .json_io import logical_jsonl_sha256


_CHECKPOINT = re.compile(r"checkpoint-(\d+)")
_JOURNAL = re.compile(r"(?:train_|validation_)(?:ordinary(?:_candidates)?|teacher|journal)\.jsonl"
                      r"|generation_[0-9a-f]+\.jsonl|judge_requests\.jsonl|validation_answers\.json")
_REQUIRED = ("trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth", "adapter_config.json")
_WEIGHTS = ("adapter_model.safetensors", "adapter_model.bin")


def _resume_step(path, expected):
    try:
        state = json.loads((path / "trainer_state.json").read_bytes())
        step, maximum = state["global_step"], state["max_steps"]
        return type(step) is int and type(maximum) is int and maximum > 0 and 0 <= step <= maximum and step == expected
    except (OSError, ValueError, TypeError, KeyError):
        return False


def _final_arm_complete(arm):
    if not (arm / "adapter_config.json").is_file() or not any(
            (arm / name).is_file() and (arm / name).stat().st_size for name in _WEIGHTS):
        return False
    from .training import validate_completed_schedule
    try:
        manifest = json.loads((arm / "training_manifest.json").read_bytes())
        state = json.loads((arm / "trainer_state.json").read_bytes())
        validate_completed_schedule(state, manifest["training_config"], manifest["rows"])
    except (OSError, ValueError, TypeError, KeyError, ArithmeticError):
        return False
    return True


def complete_checkpoints(arm):
    arm = Path(arm)
    if not arm.is_dir():
        return []

    def nonempty(path):
        return path.is_file() and path.stat().st_size > 0

    found = []
    for path in arm.iterdir():
        match = _CHECKPOINT.fullmatch(path.name)
        if (match and not path.is_symlink() and path.is_dir()
                and all(nonempty(path / name) for name in _REQUIRED)
                and any(nonempty(path / name) for name in _WEIGHTS) and _resume_step(path, int(match[1]))):
            found.append((int(match[1]), path))
    return [path for _, path in sorted(found, reverse=True)]


def archive_superseded_steps(arm, global_step, backup_arm=None):
    """Move observations newer than a restored checkpoint out of both active trees."""
    arm = Path(arm)
    roots = [arm]
    if backup_arm is not None and Path(backup_arm).resolve() != arm.resolve():
        roots.append(Path(backup_arm))
    archive_name = None
    for root in roots:
        for category in ("losses/microbatches", "losses/optimizer_steps", "validation"):
            for path in (root / category).glob("step-*"):
                match = re.fullmatch(r"step-([0-9]+)", path.stem)
                if match is None or int(match[1]) <= global_step:
                    continue
                if archive_name is None:
                    archive_name = Path(tempfile.mkdtemp(prefix="superseded-progress-", dir=root)).name
                dest = root / archive_name / category / path.name
                if dest.exists():  # A periodic backup already copied the local archive.
                    dest = Path(tempfile.mkdtemp(prefix="superseded-progress-", dir=root)) / category / path.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                path.rename(dest)


def prune_checkpoints(arm, backup_arm=None, *, live_training=False):
    checkpoints = complete_checkpoints(arm)
    if not live_training:
        for path in checkpoints[2:]:
            shutil.rmtree(path)
    if not backup_arm or not checkpoints:
        return
    backup = complete_checkpoints(backup_arm)
    mirrored = {path.name for path in backup}
    if any(path.name not in mirrored for path in checkpoints[:2]):
        raise ValueError(f"Newest checkpoints have not been backed up under {backup_arm}")
    for checkpoint in checkpoints[:2]:
        other = Path(backup_arm) / checkpoint.name
        if any(path.is_file() and (not (other / path.name).is_file()
                                   or (other / path.name).stat().st_size != path.stat().st_size)
               for path in checkpoint.iterdir()):
            raise ValueError(f"Incomplete checkpoint backup: {other}")
    protected = {path.name for path in (checkpoints if live_training else checkpoints[:2])}
    for path in backup[2:]:
        if path.name not in protected:
            shutil.rmtree(path)


def _digest(path, opener=open):
    with opener(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").digest()


@contextmanager
def _stage_archive(destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
        staged = Path(scratch) / destination.name
        yield staged
        with staged.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(staged, destination)


def archive_journals(root, backup=None, *, heldout_only=False):
    """Archive only completed sweep journals; leave public results in plain JSONL."""
    root = Path(root)
    paths = set()
    if heldout_only:
        scopes = [(root / "eval" / arm).glob("*.json*") for arm in ("base", "sft", "dpo", "crsecpo")]
    else:
        scopes = [(root / scope).rglob("*.json*") for scope in ("pairs", "eval", "checkpoints")]
    for files in scopes:
        for path in files:
            relative = path.relative_to(root)
            if any(part.startswith(".") or ".crsecpo-versions" in part or ".interrupted." in part
                   for part in relative.parts):
                continue
            name = path.name.removesuffix(".refs.gz").removesuffix(".gz")
            if (not path.is_symlink() and path.is_file() and path.stat().st_size
                    and _JOURNAL.fullmatch(name)):
                paths.add(path.with_name(name))

    for path in sorted(paths):
        with lock_data_paths(path):
            backup_path = Path(backup) / path.relative_to(root) if backup else None
            _archive_journal(path, backup_path)


def _archive_journal(path, backup_path):
    alternatives = [path.with_name(path.name + suffix) for suffix in (".gz", ".refs.gz")]
    if path.exists():
        wanted = _digest(path)
        compressed = _compress_exact(path, wanted)
        if path.suffix == ".jsonl" and (path.parent / "results.jsonl").is_file():
            with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
                candidate = Path(scratch) / alternatives[1].name
                useful = write_reference_archive(path, candidate, wanted)
                if useful and candidate.stat().st_size < compressed.stat().st_size:
                    if reference_archive_sha256(candidate, results=path.parent / "results.jsonl") != wanted:
                        raise ValueError(f"Could not verify deduplicated journal: {path}")
                    with candidate.open("rb") as handle:
                        os.fsync(handle.fileno())
                    os.replace(candidate, alternatives[1])
                    compressed = alternatives[1]
    else:
        present = [archive for archive in alternatives if archive.is_file()]
        hashes = {logical_jsonl_sha256(archive) for archive in present}
        if len(hashes) != 1:
            raise ValueError(f"Missing or inconsistent archives for {path}")
        compressed = min(present, key=lambda archive: archive.stat().st_size)
        wanted = bytes.fromhex(hashes.pop())

    if backup_path is not None:
        backup_zip = backup_path.with_name(compressed.name)
        if not backup_zip.is_file() or _digest(backup_zip) != _digest(compressed):
            with _stage_archive(backup_zip) as staged:
                shutil.copyfile(compressed, staged)
                restored_hash = (reference_archive_sha256(
                    staged, results=backup_path.parent / "results.jsonl")
                    if compressed.name.endswith(".refs.gz") else _digest(staged, gzip.open))
                if restored_hash != wanted:
                    raise ValueError(f"Could not verify archived backup: {backup_path}")
        elif bytes.fromhex(logical_jsonl_sha256(backup_zip)) != wanted:
            raise ValueError(f"Could not verify archived backup: {backup_path}")
        backup_path.unlink(missing_ok=True)
        for alternative in alternatives:
            if alternative != compressed:
                backup_path.with_name(alternative.name).unlink(missing_ok=True)
    if path.exists() and _digest(path) != wanted:
        raise ValueError(f"Journal changed during archival: {path}")
    path.unlink(missing_ok=True)
    for alternative in alternatives:
        if alternative != compressed:
            alternative.unlink(missing_ok=True)


_VERSION = re.compile(r"[0-9a-f]{64}(?:-[0-9a-f]{32})?")


def _keep_versions(anchor, members):
    """Retain the current publication and its newest verifiable fallback."""
    current = committed_version(anchor)
    if current is None:
        return []
    def valid(path):
        try:
            return _fingerprint(path, members) == path.name.split("-", 1)[0]
        except (OSError, EOFError):
            return False

    if not valid(current):
        raise ValueError(f"Cannot prune corrupt current publication: {current}")
    candidates = sorted(
        (path for path in current.parent.iterdir() if path != current and not path.is_symlink()
         and path.is_dir() and _VERSION.fullmatch(path.name)),
        key=lambda path: (path.stat().st_mtime_ns, path.name), reverse=True,
    )
    fallback = next((path for path in candidates if valid(path)), None)
    for path in candidates:
        if path != fallback:
            shutil.rmtree(path)
    return [current] + ([fallback] if fallback is not None else [])


def _compress_exact(path, expected):
    compressed = path.with_name(path.name + ".gz")
    try:
        if compressed.is_file() and _digest(compressed, gzip.open) == expected:
            return compressed
    except (OSError, EOFError):
        pass
    with _stage_archive(compressed) as staged:
        with path.open("rb") as source, gzip.open(staged, "wb", compresslevel=6) as target:
            shutil.copyfileobj(source, target)
        if _digest(staged, gzip.open) != expected:
            raise ValueError(f"Compressed payload differs from published export: {path}")
    return compressed


def _publish_gzip(source, destination, expected, *, link=False):
    try:
        if destination.is_file() and _digest(destination, gzip.open) == expected:
            return
    except (OSError, EOFError):
        pass
    with _stage_archive(destination) as staged:
        if link:
            os.link(source, staged)
        else:
            shutil.copyfile(source, staged)
        if _digest(staged, gzip.open) != expected:
            raise ValueError(f"Copied archive differs from published export: {destination}")


def _archive_export(path, backup_path, expected, *, snapshot_file=None):
    source = path if snapshot_file is None else snapshot_file
    compressed = _compress_exact(source, expected)
    public = path.with_name(path.name + ".gz")
    if snapshot_file is not None:
        _publish_gzip(compressed, public, expected, link=True)
    if backup_path is not None:
        _publish_gzip(compressed, backup_path.with_name(public.name), expected)
        backup_path.unlink(missing_ok=True)
    path.unlink(missing_ok=True)
    if snapshot_file is not None:
        snapshot_file.unlink(missing_ok=True)


def archive_pair_exports(root, backup=None):
    """Compress completed train/validation exports without changing their logical hashes."""
    root = Path(root)
    backup = Path(backup) if backup else None
    for split in ("train", "validation"):
        pairs = root / "pairs" / f"{split}_pairs.jsonl"
        outcomes = root / "pairs" / f"{split}_outcomes.jsonl"
        record = pairs.with_name(pairs.name + ".exports.json")
        if not record.is_file():
            continue
        with lock_data_paths(pairs, outcomes):
            hashes = {role: hashlib.sha256(read_collection_export(path, role)).digest()
                      for role, path in (("pairs", pairs), ("outcomes", outcomes))}
            members = ("pairs.jsonl", "outcomes.jsonl", "record.json")
            versions = _keep_versions(pairs, members)
            current = versions[0] if versions else None
            for role, path in (("pairs", pairs), ("outcomes", outcomes)):
                if path.is_symlink() and (not is_version_view(path)
                        or os.readlink(path) != version_view_target(pairs, path, role + ".jsonl")):
                    raise ValueError(f"Unexpected export link: {path}")
                _archive_export(path, None if backup is None else backup / path.relative_to(root),
                                hashes[role], snapshot_file=None if current is None else current / f"{role}.jsonl")
            for fallback in versions[1:]:
                for name in members[:2]:
                    path = fallback / name
                    if path.is_file():
                        _compress_exact(path, _digest(path))
                        path.unlink()

    frozen = root / "frozen_train" / "train_pairs.jsonl"
    selection_file = frozen.parent / "selection_manifest.json"
    if selection_file.is_file():
        with lock_data_paths(frozen):
            expected = bytes.fromhex(json.loads(selection_file.read_text())["output_sha256"])
            _archive_export(frozen, None if backup is None else backup / frozen.relative_to(root), expected)


def prune_eval_publications(root):
    root = Path(root)
    for scope in ("eval", "aggregate", "checkpoints"):
        for directory in (root / scope).rglob("results.jsonl" + VERSION_SUFFIX):
            if directory.is_symlink() or any(part.startswith(".") or ".interrupted." in part
                                             for part in directory.relative_to(root).parts):
                continue
            parent = directory.parent
            anchor = parent / "results.jsonl"
            manifest = parent / "aggregate_manifest.json"
            members = ["results.jsonl", "summary.json"]
            locks = [anchor, parent / "summary.json"]
            if manifest.is_file():
                members.append(manifest.name)
                locks.append(manifest)
            with lock_data_paths(*locks):
                _keep_versions(anchor, members)


def evict_verified(local, backup, *, adapter_only=False):
    """Verify retained artifacts before releasing the local copy and redundant resume state."""
    local, backup = Path(local), Path(backup)
    if not local.exists():
        if adapter_only:
            make_adapter_only(backup)
        return
    local_real, backup_real = local.resolve(), backup.resolve()
    if (local.is_symlink() or backup.is_symlink() or local_real == backup_real
            or local_real in backup_real.parents or backup_real in local_real.parents):
        raise ValueError("local and backup run directories must be independent")
    if not all((root / "storage_finalized").is_file() for root in (local, backup)):
        raise ValueError(f"Cannot evict a run before archival and backup complete: {local}")
    # Final adapter and Trainer evidence on Drive must match evaluation. Every
    # retained local file (including that evidence) must still match Drive.
    final_steps = _verified_final_steps(backup) if adapter_only else {}
    for directory, dirs, names in os.walk(local):
        source_dir = Path(directory)
        dirs[:] = [name for name in dirs if not name.endswith(VERSION_SUFFIX)]
        if any((Path(directory) / name).is_symlink() for name in dirs):
            raise ValueError(f"Cannot verify symlinked backup directory under {directory}")
        if backup / source_dir.relative_to(local) in final_steps:
            dirs[:] = [name for name in dirs if not _CHECKPOINT.fullmatch(name)]
        for name in names:
            source = Path(directory) / name
            # flock is local to the live inode. The lock is recreated on open.
            if name.endswith(".exports.lock") and not source.is_symlink() and source.stat().st_size == 0:
                continue
            destination = backup / source.relative_to(local)
            if not destination.is_file() or _digest(source) != _digest(destination):
                raise ValueError(f"Cannot evict before the Drive copy is verified: {destination}")
    shutil.rmtree(local)
    _remove_resume_state(final_steps)


def _verified_final_steps(root):
    from .inference import ADAPTER_IDENTITY_VERSION, adapter_content_sha256

    root = Path(root)
    checkpoints = root / "checkpoints"
    if not checkpoints.is_dir():
        return {}
    if root.is_symlink() or checkpoints.is_symlink() or not (root / "storage_finalized").is_file():
        raise ValueError(f"Cannot remove resume state before archival: {root}")
    final_steps = {}
    for arm in ("sft", "dpo", "crsecpo"):
        directory = checkpoints / arm
        if directory.is_symlink():
            raise ValueError(f"Cannot prune a symlinked run: {directory}")
        if not directory.is_dir():
            raise ValueError(f"Missing finalized adapter: {directory}")
        protocol = json.loads((root / "eval" / arm / "protocol.json").read_text())
        identity = protocol["checkpoints"][arm]["backend_identity"]
        adapter = identity.get("adapter", identity)
        if adapter.get("schema_version") != ADAPTER_IDENTITY_VERSION:
            # Older runs hashed their entire checkpoint tree. Removing files would
            # invalidate their recorded identity, so keep them intact.
            print(f"Keeping legacy resume checkpoints for {directory}")
            continue
        state = directory / "trainer_state.json"
        if (identity.get("training_complete") is not True
                or identity.get("trainer_state_sha256") != _digest(state).hex()
                or adapter.get("adapter_sha256") != adapter_content_sha256(directory)):
            raise ValueError(f"Final adapter evidence does not match evaluation: {directory}")
        final_steps[directory] = json.loads(state.read_bytes())["global_step"]
    return final_steps


def _remove_resume_state(final_steps):
    for directory, step in final_steps.items():
        archive_superseded_steps(directory, step)
        for path in directory.iterdir():
            if _CHECKPOINT.fullmatch(path.name) and path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)


def make_adapter_only(root):
    """Remove resume checkpoints only for variants whose final evaluated adapters are intact."""
    _remove_resume_state(_verified_final_steps(root))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("latest", "resume-source", "prune", "archive", "archive-heldout",
                                           "evict", "adapter-only"))
    parser.add_argument("path")
    parser.add_argument("backup", nargs="?")
    parser.add_argument("--live-training", action="store_true")
    parser.add_argument("--adapter-only", action="store_true", help="Prune finalized variant resume state during eviction")
    args = parser.parse_args()
    if args.action in {"latest", "resume-source"}:
        if args.action == "resume-source" and _final_arm_complete(Path(args.path)):
            print("complete")
        elif checkpoints := complete_checkpoints(args.path):
            print(checkpoints[0])
    elif args.action == "prune":
        prune_checkpoints(args.path, args.backup, live_training=args.live_training)
    elif args.action == "evict":
        if not args.backup:
            parser.error("eviction requires a backup directory")
        evict_verified(args.path, args.backup, adapter_only=args.adapter_only)
    elif args.action == "adapter-only":
        make_adapter_only(args.path)
    elif args.action == "archive-heldout":
        archive_journals(args.path, args.backup, heldout_only=True)
    else:
        archive_journals(args.path, args.backup)
        archive_pair_exports(args.path, args.backup)
        prune_eval_publications(args.path)


if __name__ == "__main__":
    main()
