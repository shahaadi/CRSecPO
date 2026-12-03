"""Restore committed journal chunks into the ordinary local files used by the sweep."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import stat

from .collection_exports import lock_data_paths
from .eval_archive import is_validation_results
from .journal_backup import (separate_trees, STORE_NAME, _open_regular, chunk_backup_identity, copy_chunk_backup, has_chunk_backup,
                             is_active_journal, journal_lock)
from .progress import watch
from .json_io import archived_jsonl_path, logical_jsonl_sha256, sha256, stage_file


def _safe_local(root, relative):
    path = root / relative
    if path.is_symlink() or path.parent.resolve() != path.parent:
        raise ValueError(f"Cannot restore a journal through a symlink: {path}")
    return path


def _regular_version(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if stat.S_ISREG(info.st_mode):
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _restore_chunk(source, target):
    # A retry can already have the entire journal in place. Verify the remote
    # blocks without allocating a second local copy.
    initial = _regular_version(target)
    if initial is not None:
        size, expected = chunk_backup_identity(source)
        try:
            matches = initial[2] == size and sha256(target) == expected.hex()
        except (FileNotFoundError, PermissionError):
            matches = False
        if matches and copy_chunk_backup(source) == expected and _regular_version(target) == initial:
            return
    with stage_file(target) as staged:
        with staged.open("wb") as handle:
            expected = copy_chunk_backup(source, handle)
        if sha256(staged) != expected.hex():
            raise ValueError(f"Could not verify restored journal: {target}")


@watch("restoring journal chunks", persist=False)
def restore_journals(mirror, local, *, retry=False):
    mirror, local = separate_trees(mirror, local)

    def fail(error):
        raise error

    for directory, dirs, files in os.walk(mirror, onerror=fail):
        parent = Path(directory)
        if STORE_NAME in dirs:
            dirs.remove(STORE_NAME)
            store = parent / STORE_NAME
            if store.is_symlink():
                raise ValueError(f"Refusing symlinked journal backup store: {store}")
            for entry in store.iterdir():
                source = parent / entry.name
                with journal_lock(source):
                    if not has_chunk_backup(source):
                        continue  # No published manifest for this journal.
                    relative = source.relative_to(mirror)
                    if not is_active_journal(relative):
                        raise ValueError(f"Unexpected journal backup path: {relative}")
                    _restore_chunk(source, _safe_local(local, relative))
        if retry:
            # A disconnect can leave a reconstructed raw journal from a previous
            # snapshot. If the mirror has since finalized it, that raw file would
            # hide the newer verified archive after rsync.
            mirrored_names = set(files)
            journals = {name.removesuffix(".gz").removesuffix(".refs") for name in files
                        if name.endswith((".jsonl.gz", ".jsonl.refs.gz")) or name == "validation_answers.json.gz"}
            # Reference journals use the sibling result rows as their dictionary.
            for name in sorted(journals, key=lambda name: name != "results.jsonl"):
                source = parent / name
                relative = source.relative_to(mirror)
                validation_file = (name in ("results.jsonl", "validation_answers.json")
                                   and relative.parts[0] in ("checkpoints", "eval")
                                   and is_validation_results(relative.with_name("results.jsonl")))
                if not (is_active_journal(relative) or validation_file):
                    continue
                target = _safe_local(local, relative)
                if not target.is_file():
                    # rsync already checked this directory. One matching local archive
                    # cannot mask another representation. Only conflicts need Drive I/O.
                    local_archives = [path for suffix in (".gz", ".refs.gz")
                                      if (path := target.with_name(name + suffix)).is_file()]
                    if not local_archives or (len(local_archives) == 1
                                              and local_archives[0].name in mirrored_names):
                        continue
                with journal_lock(source):
                    if source.exists() or has_chunk_backup(source):
                        continue
                    stale = [target] if target.is_file() else []
                    for suffix in (".gz", ".refs.gz"):
                        alternate = target.with_name(target.name + suffix)
                        if alternate.is_file() and not source.with_name(source.name + suffix).exists():
                            stale.append(alternate)
                    if stale:
                        remote_archive = archived_jsonl_path(source)
                        if remote_archive is None:
                            raise ValueError(f"Missing finalized journal archive: {source}")
                        local_archive = _safe_local(local, remote_archive.relative_to(mirror))
                        if logical_jsonl_sha256(local_archive) != logical_jsonl_sha256(remote_archive):
                            raise ValueError(f"Could not verify restored archive for {target}")
                        for obsolete in stale:
                            obsolete.unlink()


@watch("restoring the shared journal", persist=False)
def restore_shared_teachers(mirror, local):
    """Restore missing shared teachers before a variant appends its new answers."""
    mirror, local = separate_trees(mirror, local)
    for name in ("train_teacher.jsonl", "validation_teacher.jsonl"):
        source, target = mirror / name, _safe_local(local, Path(name))
        if target.is_file() or archived_jsonl_path(target) is not None:
            continue
        if not (has_chunk_backup(source) or source.is_file()):
            continue
        with lock_data_paths(target), journal_lock(source):
            if target.is_file() or archived_jsonl_path(target) is not None:
                continue
            if has_chunk_backup(source):
                _restore_chunk(source, target)
            elif source.is_file() and not source.is_symlink():
                with stage_file(target) as staged:
                    initial = _regular_version(source)
                    expected = hashlib.sha256()
                    with _open_regular(source) as incoming, staged.open("wb") as output:
                        while block := incoming.read(1024 * 1024):
                            expected.update(block)
                            output.write(block)
                    if initial is None or _regular_version(source) != initial or sha256(staged) != expected.hexdigest():
                        raise ValueError(f"Could not verify restored shared teacher: {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "shared_teacher"))
    parser.add_argument("mirror", type=Path)
    parser.add_argument("local", type=Path)
    parser.add_argument("--retry", action="store_true")
    args = parser.parse_args()
    if args.mode == "shared_teacher":
        restore_shared_teachers(args.mirror, args.local)
    else:
        restore_journals(args.mirror, args.local, retry=args.retry)
