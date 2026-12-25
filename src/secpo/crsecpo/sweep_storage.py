"""Checkpoint retention and lossless archival for completed prompt sweeps."""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager, nullcontext
import errno
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import tempfile
import zlib

from .aggregate_mirror import full_fallback_hashes, verify_aggregate_for_eviction
from .aggregate_results import REFERENCE_NAME, read_reference, verify_reference
from .artifact_versions import (VERSION_SUFFIX, _fingerprint, committed_version, is_version_view,
                                version_view_target)
from .collection_exports import collection_export_hashes, lock_data_paths
from .eval_archive import (is_validation_results, validation_archive_inputs, validation_input_file,
                           verify_gzip_archive, verify_reference_archive, write_reference_archive)
from .progress import watch
from .json_io import copy_jsonl_bytes, sha256, stage_file
from .journal_backup import (STORE_NAME, _open_regular, chunk_backup_sha256, copy_chunk_backup, has_chunk_backup,
                             is_active_journal, journal_lock, manifest_path, mirror_lock, publish_journal,
                             retire_chunk_backup, separate_trees)


_CHECKPOINT = re.compile(r"checkpoint-(\d+)")
_JOURNAL = re.compile(r"(?:train_|validation_)(?:ordinary(?:_candidates)?|teacher|journal)\.jsonl"
                      r"|generation_[0-9a-f]+\.jsonl|judge_requests\.jsonl|validation_answers\.json")
_VALIDATION_INPUTS = re.compile(r"inputs-([0-9a-f]{64})\.json\.gz")


def _clone_file(source, destination):
    """Request a copy-on-write clone, with no fallback that copies the data."""
    if sys.platform == "darwin":
        import ctypes
        clonefile = getattr(ctypes.CDLL(None, use_errno=True), "clonefile", None)
        if clonefile is None:
            raise OSError("filesystem cloning unavailable")
        if clonefile(os.fsencode(source), os.fsencode(destination), 1) != 0:  # CLONE_NOFOLLOW
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))
    elif sys.platform.startswith("linux"):
        import fcntl
        # Linux fs.h, also exposed by Python's fcntl module starting in 3.12.
        with source.open("rb") as original, destination.open("xb") as clone:
            fcntl.ioctl(clone, getattr(fcntl, "FICLONE", 0x40049409), original.fileno())
    else:
        raise OSError("filesystem cloning unavailable")


def share_tokenizer_extents(staged, cache):
    """Share blocks across identical new exports while keeping each independently writable."""
    if not cache:
        return
    directory = Path(cache)
    try:
        info = directory.lstat()
        if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o022
                or info.st_dev != staged.stat().st_dev):
            return
        checksum = sha256(staged)
        reference = directory / f"tokenizer-{checksum}.json"
        with tempfile.TemporaryDirectory(dir=staged.parent) as temporary:
            clone = Path(temporary) / "tokenizer.json"
            if not reference.exists():
                _clone_file(staged, clone)
                # Only the private cache entry gets this link. The newly saved
                # tokenizer already has its own, copy-on-write inode.
                os.link(clone, reference)
            elif not reference.is_symlink() and reference.is_file():
                _clone_file(reference, clone)
                if sha256(clone) == checksum:
                    shutil.copystat(staged, clone)
                    os.replace(clone, staged)
    except OSError:
        # Unsupported filesystems, interrupted caches and creation races leave
        # the original, fully serialized tokenizer available for publication.
        return


def _final_arm_complete(arm):
    from .checkpoints import checkpoint_state
    from .training import validate_completed_schedule
    try:
        manifest = json.loads((arm / "training_manifest.json").read_bytes())
        state = checkpoint_state(arm, resume=False)
        validate_completed_schedule(state, manifest["training_config"], manifest["rows"])
    except (OSError, ValueError, TypeError, KeyError, ArithmeticError):
        return False
    return True


def release_resume_state(arm, backup=None):
    """Delete a finished arm's resume checkpoints once every copy holds the final adapter."""
    from .inference import adapter_content_sha256
    copies = [Path(path) for path in (arm, backup) if path]
    if any(path.is_symlink() or not _final_arm_complete(path) for path in copies):
        raise ValueError(f"Keeping resume checkpoints: the final adapter is not complete everywhere: {arm}")
    if len({adapter_content_sha256(path) for path in copies}) != 1:
        raise ValueError(f"Keeping resume checkpoints: the backup adapter differs: {arm}")
    for path in copies:
        for child in path.iterdir():
            if _CHECKPOINT.fullmatch(child.name) and child.is_dir() and not child.is_symlink():
                shutil.rmtree(child)


def _regular_size(path):
    """Check type and length together when inspecting a mounted checkpoint."""
    try:
        info = path.stat()
    except OSError as error:
        if error.errno in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP):
            return -1
        raise
    return info.st_size if stat.S_ISREG(info.st_mode) else -1


def complete_checkpoints(arm):
    arm = Path(arm)
    if not arm.is_dir():
        return []

    from .checkpoints import checkpoint_state
    found = []
    with os.scandir(arm) as entries:
        for entry in entries:
            match = _CHECKPOINT.fullmatch(entry.name)
            if not match or not entry.is_dir(follow_symlinks=False):
                continue
            path = arm / entry.name
            step = int(match[1])
            try:
                state = checkpoint_state(path)
            except ValueError:
                continue
            if state["global_step"] == step:
                found.append((step, path))
    return [path for _, path in sorted(found, reverse=True)]


def archive_interrupted_arm(arm, backup=None):
    """Move the interrupted local and mirrored arm while the caller holds its writer lock."""
    from .journal_backup import mirror_lock, separate_trees

    arm = Path(arm)
    remote = Path(backup) if backup else None
    if remote is not None:
        separate_trees(arm, remote)
    with mirror_lock(remote.parent.parent / "pairs") if remote is not None else nullcontext():
        for path in (arm, remote):
            if path is None or not path.exists():
                continue
            if path.is_symlink() or _final_arm_complete(path) or complete_checkpoints(path):
                raise ValueError(f"Refusing to archive a linked or resumable arm: {path}")
        if remote is not None and (remote / "training_manifest.json").is_file():
            from .training import _run_identity
            local_manifest = json.loads((arm / "training_manifest.json").read_bytes())
            remote_manifest = json.loads((remote / "training_manifest.json").read_bytes())
            if _run_identity(local_manifest) != _run_identity(remote_manifest):
                raise ValueError(f"Interrupted backup has a different training identity: {remote}")
        archive = Path(tempfile.mkdtemp(prefix=arm.name + ".interrupted.", dir=arm.parent))
        if remote is not None and remote.is_dir():
            remote_archive = remote.parent / archive.name
            remote_archive.mkdir(exist_ok=True)
            remote.rename(remote_archive / "run")
        arm.rename(archive / "run")
        return archive / "run"


def archive_superseded_steps(arm, global_step, backup_arm=None):
    """Move observations newer than a restored checkpoint out of both active trees."""
    arm = Path(arm)
    roots = [arm]
    if backup_arm is not None and Path(backup_arm).resolve() != arm.resolve():
        roots.append(Path(backup_arm))
    archive_name = None
    for root in roots:
        for category in ("losses/microbatches", "losses/optimizer_steps", "losses/validation_batches", "validation"):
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
                if category == "validation":
                    # A rewound step must also be readable from the superseded tree.
                    for inputs in path.parent.glob("inputs-*.json.gz"):
                        archived = dest.parent / inputs.name
                        if not archived.exists():
                            with stage_file(archived) as staged:
                                shutil.copyfile(inputs, staged)
                path.rename(dest)


def prune_checkpoints(arm, backup_arm=None, *, live_training=False):
    if backup_arm:
        arm, backup_arm = separate_trees(arm, backup_arm)
    checkpoints = complete_checkpoints(arm)
    if not backup_arm or not checkpoints:
        if not live_training:
            for path in checkpoints[2:]:
                shutil.rmtree(path)
        return
    backup = complete_checkpoints(backup_arm)
    mirrored = {path.name for path in backup}
    if any(path.name not in mirrored for path in checkpoints[:2]):
        raise ValueError(f"Newest checkpoints have not been backed up under {backup_arm}")
    for checkpoint in checkpoints[:2]:
        other = Path(backup_arm) / checkpoint.name
        for path in checkpoint.iterdir():
            size = _regular_size(path)
            if size >= 0 and _regular_size(other / path.name) != size:
                raise ValueError(f"Incomplete checkpoint backup: {other}")
    if not live_training:
        for path in checkpoints[2:]:
            shutil.rmtree(path)
    protected = {path.name for path in (checkpoints if live_training else checkpoints[:2])}
    for path in backup[2:]:
        if path.name not in protected:
            shutil.rmtree(path)


def _digest(path, opener=open):
    with opener(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").digest()


def _public_artifacts(scope, *, publications=False, repack=False):
    """Inspect publication roots without walking their private or interrupted contents."""
    if not scope.is_dir():
        return

    def fail(error):
        raise error

    for directory, dirs, names in os.walk(scope, onerror=fail):
        parent = Path(directory)
        if scope.name == "eval" and is_validation_results(parent / "results.jsonl"):
            from .evaluation import completed_validation_report
            # A final-only sweep may finish while an earlier full sweep still
            # has resumable generation or grading journals at another step.
            if not completed_validation_report(parent):
                dirs.clear()
                continue
        if publications:
            version_root = "results.jsonl" + VERSION_SUFFIX
            if version_root in dirs:
                yield parent / version_root
        else:
            if STORE_NAME in dirs and not repack and not (parent / STORE_NAME).is_symlink():
                yield from (parent / STORE_NAME).glob("*/manifest.json")
            for name in names:
                if name.startswith(".") or ".json" not in name:
                    continue
                if not repack or name.endswith((".jsonl.gz", ".jsonl.refs.gz")):
                    yield parent / name
        dirs[:] = [name for name in dirs if not name.startswith(".") and ".interrupted." not in name
                   and VERSION_SUFFIX not in name]


def archive_journals(root, backup=None, *, heldout_only=False, repack_validation=False):
    """Archive journals and completed validation steps, preserving held-out public results."""
    root = Path(root)
    if backup:
        root, backup = separate_trees(root, backup)
    paths = set()
    validation_rows = set()
    if repack_validation:
        scopes = [_public_artifacts(root / scope, repack=True) for scope in ("checkpoints", "eval")]
    elif heldout_only:
        scopes = []
        for arm in ("base", "sft", "dpo", "crsecpo", "v0", "v1", "v2", "v3", "v4", "E-DPO"):
            parent = root / "eval" / arm
            scopes.extend((parent.glob("*.json*"), (parent / STORE_NAME).glob("*/manifest.json")))
    else:
        scopes = [_public_artifacts(root / scope) for scope in ("pairs", "eval", "checkpoints")]
    for files in scopes:
        for path in files:
            relative = path.relative_to(root)
            chunk_manifest = path.name == "manifest.json" and path.parent.parent.name == STORE_NAME
            if chunk_manifest:
                path = path.parents[2] / path.parent.name
                relative = path.relative_to(root)
                if not is_active_journal(relative):
                    raise ValueError(f"Unexpected journal backup path: {relative}")
            if any(part.startswith(".") or ".crsecpo-versions" in part or ".interrupted." in part
                   for part in relative.parts):
                continue
            if repack_validation and not is_validation_results(path.with_name("results.jsonl")):
                continue
            if (not repack_validation and path.name in ("results.jsonl", "results.jsonl.gz")
                    and is_validation_results(path.with_name("results.jsonl"))
                    and (path.parent / "summary.json").is_file()):
                validation_rows.add(path.with_name("results.jsonl"))
                continue
            if chunk_manifest:
                paths.add(path)
                continue
            if path.parent.name == "validation" and (match := _VALIDATION_INPUTS.fullmatch(path.name)):
                expected = bytes.fromhex(match[1])
                digests = verify_gzip_archive(path)
                if digests.journal != expected:
                    raise ValueError(f"Corrupt shared validation inputs: {path}")
                if backup:
                    _publish_gzip(path, Path(backup) / relative, digests.compressed)
                continue
            name = path.name.removesuffix(".refs.gz").removesuffix(".gz")
            if (_JOURNAL.fullmatch(name) and not path.is_symlink() and path.is_file()
                    and (path.stat().st_size or (backup and path.suffix == ".jsonl"
                                                and has_chunk_backup(Path(backup) / relative)))):
                paths.add(path.with_name(name))

    for path in sorted(paths):
        # Archived-only migration uses the same journal lock as finalization
        # and regrading without creating per-file export lock files on Drive.
        with nullcontext() if repack_validation else lock_data_paths(path):
            backup_path = Path(backup) / path.relative_to(root) if backup else None
            mirror_lock = journal_lock(backup_path) if backup_path is not None and path.suffix == ".jsonl" else nullcontext()
            validation_journal = path.suffix == ".jsonl" and is_validation_results(path.with_name("results.jsonl"))
            source_lock = journal_lock(path) if validation_journal or has_chunk_backup(path) else nullcontext()
            with source_lock, mirror_lock, ExitStack() as scratch:
                if repack_validation and any(os.path.lexists(journal) or has_chunk_backup(journal)
                                             for journal in (path, backup_path) if journal is not None):
                    continue
                _archive_journal(path, backup_path, repack=scratch if repack_validation else None)
    # Finish journal-to-result references while their original dictionaries are
    # still available. Each dictionary can then be archived independently.
    for path in sorted(validation_rows):
        _archive_validation_results(path, Path(backup) / path.relative_to(root) if backup else None)


def _gzip_fits(source, destination, limit):
    """Stop compressing once even the partial stream exceeds the competing archive."""
    with source.open("rb") as incoming, destination.open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=6) as target:
            while chunk := incoming.read(65536):
                target.write(chunk)
                if raw.tell() > limit:
                    return False
        return raw.tell() <= limit


def _smallest_journal_archive(path):
    results = path.parent / "results.jsonl"
    if path.suffix != ".jsonl" or not (results.is_file() or results.with_suffix(".jsonl.gz").is_file()):
        return _compress_exact(path, None)

    expected = _digest(path)
    with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
        references = Path(scratch) / (path.name + ".refs.gz")
        inputs = validation_archive_inputs(path)
        have_refs = bool(inputs and inputs[1]) and write_reference_archive(path, references, expected, inputs=inputs)
        if have_refs:
            # The larger legacy encoding usually loses well before EOF.
            alternate = Path(scratch) / "answer-only" / references.name
            alternate.parent.mkdir()
            if write_reference_archive(path, alternate, expected, max_bytes=references.stat().st_size):
                os.replace(alternate, references)
        else:
            have_refs = write_reference_archive(path, references, expected)
        if not have_refs:
            references.unlink(missing_ok=True)
            return _compress_exact(path, expected)
        plain = Path(scratch) / (path.name + ".gz")
        if _gzip_fits(path, plain, references.stat().st_size):
            winner = plain
            digests = verify_gzip_archive(winner)
        else:
            winner = references
            digests = verify_reference_archive(winner, results=results)
        if digests.journal != expected:
            raise ValueError(f"Could not verify archived journal: {path}")
        with winner.open("rb") as handle:
            os.fsync(handle.fileno())
        published = path.parent / winner.name
        os.replace(winner, published)
        return published, digests


def _pin_archive_inputs(journal, expected):
    inputs = validation_input_file(journal.parent / "results.jsonl", expected)
    if inputs.is_symlink() or not inputs.is_file():
        raise ValueError(f"Validation inputs differ from the journal archive: {journal}")
    version = _file_version(inputs)
    if _digest(inputs, gzip.open) != expected or _file_version(inputs) != version:
        raise ValueError(f"Validation inputs differ from the journal archive: {journal}")
    return inputs, version


def _results_version(raw):
    # A newly published raw file takes precedence over an archived dictionary.
    # On the source, the raw view can also follow an atomic results-version link.
    selected = raw if os.path.lexists(raw) else raw.with_suffix(".jsonl.gz")
    try:
        return selected, _file_version(selected, follow_links=True), selected.is_symlink()
    except FileNotFoundError:
        return None


def _check_archive_pins(inputs, results):
    for path, version in inputs:
        if not path.is_file() or _file_version(path) != version:
            raise ValueError(f"Validation inputs changed during journal archival: {path}")
    for raw, version in results:
        if version is None or _results_version(raw) != version:
            raise ValueError(f"Evaluation results changed during journal archival: {raw}")


def _smaller_validation_reference(path, archived, digests, scratch):
    if digests.inputs is not None or archived.is_symlink():
        return None
    inputs = validation_archive_inputs(path)
    if not inputs or not inputs[1]:
        return None
    directory = Path(scratch.enter_context(tempfile.TemporaryDirectory(dir=path.parent)))
    candidate = directory / (path.name + ".refs.gz")
    if not write_reference_archive(archived, candidate, digests.journal, inputs=inputs,
                                   max_bytes=archived.stat().st_size - 1):
        return None
    upgraded = verify_reference_archive(candidate, results=path.parent / "results.jsonl")
    if upgraded.journal != digests.journal:
        raise ValueError(f"Repacked validation journal differs from original: {path}")
    with candidate.open("rb") as handle:
        os.fsync(handle.fileno())
    return candidate, upgraded


def _archive_journal(path, backup_path, *, repack=None):
    alternatives = [path.with_name(path.name + suffix) for suffix in (".gz", ".refs.gz")]
    local_results = path.parent / "results.jsonl"
    local_version = _results_version(local_results) if path.suffix == ".jsonl" else None
    previous = None
    raw_version = None
    from_chunks = has_chunk_backup(path)
    if from_chunks:
        # Direct archival of a mirror needs no temporary uncompressed journal.
        compressed = alternatives[0]
        with stage_file(compressed) as staged:
            with gzip.open(staged, "wb", compresslevel=6) as output:
                wanted = copy_chunk_backup(path, output)
            digests = verify_gzip_archive(staged)
            if digests.journal != wanted:
                raise ValueError(f"Could not verify archived journal: {path}")
    elif path.exists():
        raw_version = _file_version(path)
        compressed, digests = _smallest_journal_archive(path)
        wanted = digests.journal
    else:
        verified = {}
        for archive in alternatives:
            if archive.is_file():
                if archive == alternatives[0]:
                    verified[archive] = verify_gzip_archive(archive)
                else:
                    plain = verified.get(alternatives[0])
                    equivalent = (plain.journal if plain and is_validation_results(path.parent / "results.jsonl")
                                  else None)
                    reference = verify_reference_archive(archive, superseded_by=equivalent)
                    if reference is not None:
                        verified[archive] = reference
        if len({item.journal for item in verified.values()}) != 1:
            raise ValueError(f"Missing or inconsistent archives for {path}")
        compressed = min(verified, key=lambda archive: archive.stat().st_size)
        digests = verified[compressed]
        wanted = digests.journal
        if repack is not None:
            version = _file_version(compressed)
            if upgraded := _smaller_validation_reference(path, compressed, digests, repack):
                previous = compressed, version
                compressed, digests = upgraded

    input_pins = []
    result_pins = [(local_results, local_version)] if digests.results is not None else []
    if digests.inputs is not None:
        for journal in (path, backup_path):
            if journal is not None:
                input_pins.append(_pin_archive_inputs(journal, digests.inputs))
    if backup_path is not None:
        # A crash after gzip publication must never leave an older chunk
        # manifest shadowing the finished journal. Flush only a lagging snapshot.
        chunked = has_chunk_backup(backup_path)
        if chunked and chunk_backup_sha256(backup_path) != wanted:
            if path.is_file() and not from_chunks:
                snapshot = publish_journal(path, backup_path)
            else:
                # An already-archived source may need to supersede a lagging
                # second mirror. Keep the flat recovery copy on temporary disk.
                with tempfile.TemporaryDirectory() as work:
                    recovered = Path(work) / path.name
                    with recovered.open("wb") as handle:
                        copy_jsonl_bytes(path, handle)
                    snapshot = publish_journal(recovered, backup_path)
            if snapshot != wanted:
                raise ValueError(f"Chunk backup differs from final journal: {backup_path}")
        backup_zip = backup_path.with_name(compressed.name)
        # Verify the exact bytes used by the local decoder, including the sibling
        # results dictionary when the journal contains references to answers.
        if digests.results is not None:
            results = backup_path.parent / "results.jsonl"
            version = _results_version(results)
            if version is None or version[2] or not version[0].is_file():
                raise ValueError(f"Backup evaluation results differ from the journal archive: {backup_path}")
            selected = version[0]
            if _digest(selected, open if selected == results else gzip.open) != digests.results:
                raise ValueError(f"Backup evaluation results differ from the journal archive: {backup_path}")
            result_pins.append((results, version))
        if backup_zip.is_symlink() or not backup_zip.is_file() or _digest(backup_zip) != digests.compressed:
            with stage_file(backup_zip) as staged:
                shutil.copyfile(compressed, staged)
                if _digest(staged) != digests.compressed:
                    raise ValueError(f"Could not verify archived backup: {backup_path}")
                _check_archive_pins(input_pins, result_pins)
        _check_archive_pins(input_pins, result_pins)
        for alternative in alternatives:
            if alternative.name != compressed.name:
                backup_path.with_name(alternative.name).unlink(missing_ok=True)
        backup_path.unlink(missing_ok=True)
        if chunked or manifest_path(backup_path).parent.is_dir():
            retire_chunk_backup(backup_path, wanted)
    if not from_chunks:
        # Verify the bytes immediately before removing their raw representation,
        # including files on mounts with coarse timestamps.
        current = _file_version(path) if os.path.lexists(path) else None
        if current != raw_version or (current is not None and _digest(path) != wanted):
            raise ValueError(f"Journal changed during archival: {path}")
    if previous is not None:
        # Keep the original encoding readable until its replacement and mirror
        # have passed verification, including their external dictionaries.
        original, version = previous
        if _file_version(original) != version:
            raise ValueError(f"Archived journal changed during repacking: {original}")
    _check_archive_pins(input_pins, result_pins)
    if previous is not None:
        published = path.with_name(compressed.name)
        os.replace(compressed, published)
        compressed = published
    for alternative in alternatives:
        if alternative != compressed:
            alternative.unlink(missing_ok=True)
    path.unlink(missing_ok=True)
    if from_chunks:
        retire_chunk_backup(path, wanted)


_VERSION = re.compile(r"[0-9a-f]{64}(?:-[0-9a-f]{32})?")


def _keep_versions(anchor, members, *, compact_hash=None):
    """Retain the current publication and its newest verifiable fallback."""
    current = committed_version(anchor)
    if current is None:
        return []
    def valid(path):
        try:
            if "aggregate_manifest.json" in members and path != current:
                return _aggregate_fallback(path, anchor.parent, current, compact_hash)
            return _fingerprint(path, members) == path.name.split("-", 1)[0]
        except (OSError, ValueError, EOFError):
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


def _compact_pair_stream(source):
    # The canonical shared-reference rows contain mostly hex digests. Filtered
    # DEFLATE helps these files; leave short exports and inline text alone.
    if os.fstat(source.fileno()).st_size < 64 * 1024:
        return False
    first = source.readline(8192)
    source.seek(0)
    if not first.endswith(b"\n"):
        return False
    try:
        row = json.loads(first)
    except (ValueError, RecursionError):
        return False
    return isinstance(row, dict) and row.keys() == {"candidate_ref", "id", "metadata_ref", "pair_metadata"}


def _compress_exact(path, expected, *, pair_export=False):
    compressed = path.with_name(path.name + ".gz")
    try:
        if compressed.is_file():
            if expected is None:
                expected = _digest(path)
            digests = verify_gzip_archive(compressed)
            if digests.journal == expected:
                return compressed, digests
    except (OSError, EOFError, zlib.error):
        pass
    with stage_file(compressed) as staged:
        with path.open("rb") as source:
            if pair_export and _compact_pair_stream(source):
                compressor = zlib.compressobj(level=6, wbits=31, strategy=zlib.Z_FILTERED)
                with staged.open("wb") as target:
                    while chunk := source.read(128 * 1024):
                        target.write(compressor.compress(chunk))
                    target.write(compressor.flush())
            else:
                with gzip.open(staged, "wb", compresslevel=6) as target:
                    if expected is None:
                        original = hashlib.sha256()
                        while block := source.read(1024 * 1024):
                            original.update(block)
                            target.write(block)
                        expected = original.digest()
                    else:
                        shutil.copyfileobj(source, target)
        digests = verify_gzip_archive(staged)
        if digests.journal != expected:
            raise ValueError(f"Compressed payload differs from published export: {path}")
    return compressed, digests


def _publish_gzip(source, destination, compressed_sha256, *, link=False):
    # The source decoder already verified the logical payload. Check transport
    # bytes here so final eviction sees exactly the same archive in both trees.
    if not destination.is_symlink() and destination.is_file() and _digest(destination) == compressed_sha256:
        return
    with stage_file(destination) as staged:
        if link:
            os.link(source, staged)
        else:
            shutil.copyfile(source, staged)
        if _digest(staged) != compressed_sha256:
            raise ValueError(f"Copied archive differs from published export: {destination}")


def _compact_validation_rows(source, public, backup):
    compressed = source.with_suffix(".jsonl.gz")
    if source.is_symlink() or compressed.is_symlink():
        raise ValueError(f"Unexpected validation result link: {source}")
    if source.is_file():
        compressed, digests = _compress_exact(source, None)
    else:
        digests = verify_gzip_archive(compressed)
    if source != public and public.is_file() and not public.is_symlink() and _digest(public) != digests.journal:
        raise ValueError(f"Public validation results differ from their committed publication: {public}")
    if backup is not None and os.path.lexists(backup):
        if backup.is_symlink() or not backup.is_file() or _digest(backup) != digests.journal:
            raise ValueError(f"Backup validation results differ: {backup}")
    if source.is_file() and compressed.stat().st_size >= source.stat().st_size:
        if backup is not None:
            _publish_gzip(source, backup, digests.journal)
            backup.with_suffix(".jsonl.gz").unlink(missing_ok=True)
        if source != public and public.is_file():
            public.with_suffix(".jsonl.gz").unlink(missing_ok=True)
        compressed.unlink()
        return
    if backup is not None:
        _publish_gzip(compressed, backup.with_suffix(".jsonl.gz"), digests.compressed)
    if source != public:
        _publish_gzip(compressed, public.with_suffix(".jsonl.gz"), digests.compressed, link=True)
    # All replacements are verified before either raw copy becomes unavailable.
    if source.is_file() and _digest(source) != digests.journal:
        raise ValueError(f"Validation rows changed during archival: {source}")
    if backup is not None:
        backup.unlink(missing_ok=True)
    if source != public:
        public.unlink(missing_ok=True)
    source.unlink(missing_ok=True)


def _archive_validation_results(path, backup):
    summary = path.with_name("summary.json")

    def compact_version(version, public, mirror):
        # Retention uses publication order. Re-encoding a historical member
        # must not make that generation appear to be the most recent fallback.
        stamp = version.stat()
        try:
            _compact_validation_rows(version / path.name, public, mirror)
        finally:
            os.utime(version, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))

    with lock_data_paths(path, summary):
        current = committed_version(path)
        if path.is_symlink() and (current is None or os.readlink(path) != version_view_target(path, path, path.name)):
            raise ValueError(f"Unexpected validation result link: {path}")
        if current is None:
            _compact_validation_rows(path, path, backup)
            return
        members = (path.name, summary.name)
        if _fingerprint(current, members) != current.name.split("-", 1)[0]:
            raise ValueError(f"Corrupt current validation publication: {current}")
        compact_version(current, path, backup)
        for fallback in _keep_versions(path, members)[1:]:
            compact_version(fallback, fallback / path.name, None)


def _archive_export(path, backup_path, expected, *, snapshot_file=None):
    source = path if snapshot_file is None else snapshot_file
    compressed, digests = _compress_exact(source, expected, pair_export=path.name.endswith("_pairs.jsonl"))
    public = path.with_name(path.name + ".gz")
    if snapshot_file is not None:
        _publish_gzip(compressed, public, digests.compressed, link=True)
    if backup_path is not None:
        _publish_gzip(compressed, backup_path.with_name(public.name), digests.compressed)
        backup_path.unlink(missing_ok=True)
    path.unlink(missing_ok=True)
    if snapshot_file is not None:
        snapshot_file.unlink(missing_ok=True)


def archive_pair_exports(root, backup=None):
    """Compress completed train/validation exports without changing their logical hashes."""
    root = Path(root)
    if backup:
        root, backup = separate_trees(root, backup)
    else:
        backup = None
    for split in ("train", "validation"):
        pairs = root / "pairs" / f"{split}_pairs.jsonl"
        outcomes = root / "pairs" / f"{split}_outcomes.jsonl"
        record = pairs.with_name(pairs.name + ".exports.json")
        if not record.is_file():
            continue
        with lock_data_paths(pairs, outcomes):
            hashes = collection_export_hashes(pairs, outcomes)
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
                        _compress_exact(path, _digest(path), pair_export=name == "pairs.jsonl")
                        path.unlink()

    frozen = root / "frozen_train" / "train_pairs.jsonl"
    selection_file = frozen.parent / "selection_manifest.json"
    if selection_file.is_file():
        with lock_data_paths(frozen):
            expected = bytes.fromhex(json.loads(selection_file.read_text())["output_sha256"])
            _archive_export(frozen, None if backup is None else backup / frozen.relative_to(root), expected)


def _aggregate_fallback(path, directory, current, compact_hash):
    """Retain the newest complete historical report that is still readable."""
    if not (path / REFERENCE_NAME).is_file():
        return full_fallback_hashes(path, current, compact_hash) is not None
    reference = read_reference(directory, path)
    if reference is None:
        return False
    verify_reference(reference, directory)
    return True


def prune_eval_publications(root):
    root = Path(root)
    for scope in ("eval", "aggregate", "checkpoints"):
        for directory in _public_artifacts(root / scope, publications=True):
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
                locks.extend((manifest, parent / REFERENCE_NAME))
            with lock_data_paths(*locks):
                current = committed_version(anchor)
                compact_hash = None
                if current is not None and (current / REFERENCE_NAME).is_file():
                    reference = read_reference(parent, current)
                    if reference is None:
                        raise ValueError(f"Compact aggregate is missing its manifest pin: {parent}")
                    compact_hash = verify_reference(reference, parent)
                    members[0] = REFERENCE_NAME
                _keep_versions(anchor, members, compact_hash=compact_hash)


def _stat_version(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _file_version(path, *, follow_links=False):
    return _stat_version(path.stat(follow_symlinks=follow_links))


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
    with ExitStack() as locks:
        guards = locks.enter_context(_idle_writers(local_real))
        if adapter_only:
            locks.enter_context(_idle_writers(backup_real))
        locks.enter_context(mirror_lock(backup_real / "pairs"))
        _evict_locked(local_real, backup_real, adapter_only, guards)


@contextmanager
def _idle_writers(root):
    """Keep finalization, adapter-only cleanup and active run writers mutually exclusive."""
    groups = (("checkpoints", (".sft.training.lock", ".dpo.training.lock", ".crsecpo.training.lock",
                               ".E-DPO.training.lock")),
              ("eval", ("stage4.lock",)))
    with ExitStack() as locks:
        guards = set()
        for scope, names in groups:
            parent = root / scope
            if not parent.is_dir():
                continue
            if parent.is_symlink():
                raise ValueError(f"Cannot clean a symlinked run directory: {parent}")
            for name in names:
                path = parent / name
                def opener(filename, flags):
                    return os.open(filename, flags | os.O_NOFOLLOW | os.O_NONBLOCK)
                lock = locks.enter_context(open(path, "ab", opener=opener))
                info = os.fstat(lock.fileno())
                if not stat.S_ISREG(info.st_mode) or info.st_size:
                    raise ValueError(f"Unexpected contents in writer lock: {path}")
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise ValueError(f"Cannot clean a run while its writer is active: {path}") from exc
                guards.add(path)
        yield guards


def _recheck_drive_files(verified, final_steps):
    # Drive can refresh metadata or replace a file with an identical copy after
    # its first read. Rehash only affected files, then check the whole set again.
    for attempt in range(3):
        changed = [path for path, (version, _) in verified.items() if _file_version(path) != version]
        if not changed:
            return
        print(f"Drive metadata changed for {len(changed)} verified file(s), first: {changed[0]}",
              file=sys.stderr, flush=True)
        for path in changed:
            kind = "adapter" if any(parent in final_steps for parent in path.parents) else "artifact"
            error = f"Drive {kind} changed during eviction: {path}"
            if attempt == 2:
                raise ValueError(f"{error} (file metadata did not stabilize; local copy retained)")
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode) or path.parent.resolve() != path.parent:
                raise ValueError(f"{error} (file was redirected or replaced)")
            with _open_regular(path) as handle:
                initial = os.fstat(handle.fileno())
                digest = hashlib.file_digest(handle, "sha256").digest()
                final = os.fstat(handle.fileno())
                current = path.lstat()
            if digest != verified[path][1]:
                raise ValueError(f"{error} (SHA-256 mismatch; local copy retained)")
            version = _stat_version(current)
            if (not os.path.samestat(final, current) or _stat_version(initial) != _stat_version(final)
                    or _stat_version(info) != version or path.parent.resolve() != path.parent):
                version = None  # Require a stable reread even if the old metadata reappears.
            verified[path] = (version, digest)


def _evict_locked(local, backup, adapter_only, guards):
    if not all((root / "storage_finalized").is_file() for root in (local, backup)):
        raise ValueError(f"Cannot evict a run before archival and backup complete: {local}")
    # Final adapter and Trainer evidence on Drive must match evaluation. Every
    # retained local file (including that evidence) must still match Drive.
    verified = {}
    local_versions = {local: _file_version(local)}

    def record_result(path, digest, stamp):
        verified[path] = (_stat_version(stamp), digest)

    verify_aggregate_for_eviction(local, backup, on_source_verified=record_result)

    def hash_adapter_file(path):
        version = _file_version(path)
        checksum = _digest(path)
        verified[path] = (version, checksum)
        return checksum.hex()

    def record_chunk(path, version):
        # copy_chunk_backup has authenticated each chunk against its SHA-256 filename.
        verified.setdefault(path, (version, bytes.fromhex(path.stem)))

    final_steps = _verified_final_steps(backup, hash_adapter_file=hash_adapter_file) if adapter_only else {}

    def raise_walk_error(error):
        raise error

    for directory, dirs, names in os.walk(local, onerror=raise_walk_error):
        source_dir = Path(directory)
        mirror_dir = backup / source_dir.relative_to(local)
        if mirror_dir.is_symlink():
            raise ValueError(f"Cannot verify a symlinked mirror directory: {mirror_dir}")
        dirs[:] = [name for name in dirs if not name.endswith(VERSION_SUFFIX)]
        if source_dir == local / "checkpoints":
            dirs[:] = [name for name in dirs if not (name.startswith(".crsecpo-final-")
                       and not (source_dir / name).is_symlink())]
        if any((Path(directory) / name).is_symlink() for name in dirs):
            raise ValueError(f"Cannot verify symlinked backup directory under {directory}")
        if mirror_dir in final_steps:
            dirs[:] = [name for name in dirs if not _CHECKPOINT.fullmatch(name)]
        for name in dirs:
            child = source_dir / name
            local_versions[child] = _file_version(child)
        for name in names:
            source = source_dir / name
            # flock is local to the live inode. The lock is recreated on open.
            if source in guards or (name.endswith(".exports.lock") and not source.is_symlink() and source.stat().st_size == 0):
                continue
            info = source.stat()
            if not stat.S_ISREG(info.st_mode):
                raise ValueError(f"Cannot verify a nonregular local file: {source}")
            local_versions[source] = _stat_version(info)
            destination = mirror_dir / name
            if source.suffix == ".jsonl" and has_chunk_backup(destination):
                # Interrupted training trees retain their active journal format.
                # Verify the whole manifest and every chunk before local eviction.
                with journal_lock(destination):
                    manifest = manifest_path(destination)
                    verified[manifest] = (_file_version(manifest), _digest(manifest))
                    if _digest(source) != copy_chunk_backup(destination, on_verified_chunk=record_chunk):
                        raise ValueError(f"Cannot evict before the Drive copy is verified: {destination}")
                continue
            try:
                info = destination.lstat()
            except FileNotFoundError:
                info = None
            if info is not None and stat.S_ISREG(info.st_mode):
                if destination not in verified:
                    verified[destination] = (_stat_version(info), _digest(destination))
                _, expected = verified[destination]
                if _digest(source) == expected:
                    continue
            raise ValueError(f"Cannot evict before the Drive copy is verified: {destination}")
    # Only reuse hashes within this eviction. Detect replacement or modification
    # of an authenticated mirror file before discarding the recoverable local run.
    _recheck_drive_files(verified, final_steps)
    # A journal writer or manual recovery can change ordinary files even while
    # the training/evaluation stage locks are idle. Directory identities also
    # protect newly added files that were absent from the first traversal.
    for path, version in local_versions.items():
        if _file_version(path, follow_links=True) != version:
            raise ValueError(f"Local artifact changed during eviction: {path}")
    # Detach the verified tree before releasing locks or unlinking its members.
    # Any new writer using the old name then works in a separate directory.
    with tempfile.TemporaryDirectory(prefix=f".{local.name}.evicted-", dir=local.parent) as temporary:
        local.rename(Path(temporary) / "verified")
    _remove_resume_state(final_steps)


def _verified_final_steps(root, *, hash_adapter_file=sha256):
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
        state_bytes = state.read_bytes()
        if (identity.get("training_complete") is not True
                or identity.get("trainer_state_sha256") != hashlib.sha256(state_bytes).hexdigest()
                or adapter.get("adapter_sha256") != adapter_content_sha256(directory, hash_file=hash_adapter_file)):
            raise ValueError(f"Final adapter evidence does not match evaluation: {directory}")
        final_steps[directory] = json.loads(state_bytes)["global_step"]
    return final_steps


def _remove_resume_state(final_steps):
    for directory, step in final_steps.items():
        archive_superseded_steps(directory, step)
        for path in directory.iterdir():
            if _CHECKPOINT.fullmatch(path.name) and path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)


def make_adapter_only(root):
    """Remove resume checkpoints only for variants whose final evaluated adapters are intact."""
    root = Path(root)
    if root.is_symlink():
        raise ValueError(f"Cannot remove resume state from a symlinked run: {root}")
    with _idle_writers(root), mirror_lock(root / "pairs"):
        _remove_resume_state(_verified_final_steps(root))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("latest", "resume-source", "all-complete", "archive-interrupted", "prune", "archive", "archive-heldout",
                                           "evict", "adapter-only", "release-resume"))
    parser.add_argument("path")
    parser.add_argument("backup", nargs="?")
    parser.add_argument("--live-training", action="store_true")
    parser.add_argument("--adapter-only", action="store_true", help="Prune finalized variant resume state during eviction")
    parser.add_argument("--repack-validation", action="store_true",
                        help="Only repack previously archived validation journals with a smaller shared-input encoding")
    args = parser.parse_args()
    if args.repack_validation and args.action != "archive":
        parser.error("--repack-validation requires the archive action")
    if args.action == "all-complete":
        return 0 if all(_final_arm_complete(Path(args.path) / arm) for arm in ("sft", "dpo", "crsecpo")) else 1
    if args.action == "archive-interrupted":
        print(archive_interrupted_arm(args.path, args.backup))
    elif args.action in {"latest", "resume-source"}:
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
    elif args.action == "release-resume":
        release_resume_state(args.path, args.backup)
    elif args.action == "adapter-only":
        make_adapter_only(args.path)
    elif args.action == "archive-heldout":
        archive_journals(args.path, args.backup, heldout_only=True)
    else:
        archive_journals(args.path, args.backup, repack_validation=args.repack_validation)
        if not args.repack_validation:
            archive_pair_exports(args.path, args.backup)
            prune_eval_publications(args.path)


if __name__ == "__main__":
    # The file tree must stay stable during archive and verified eviction.
    with watch(f"checkpoint storage {sys.argv[1] if len(sys.argv) > 1 else ''}", persist=False):
        raise SystemExit(main())
