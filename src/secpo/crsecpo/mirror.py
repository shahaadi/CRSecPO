"""Mirror a local sweep onto Drive, detecting changes hidden by rsync's quick check."""
from __future__ import annotations

from contextlib import contextmanager
from functools import cache
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile

from . import journal_backup
from .progress import watch

FILTERS = {
    "backup": ["-aL", "--exclude=*.crsecpo-versions/", "--exclude=.crsecpo-staging-*/", "--exclude=*.exports.lock",
               "--exclude=/checkpoints/.crsecpo-final-*/", "--exclude=/checkpoints/.*.training.lock", "--exclude=/eval/stage4.lock",
               "--exclude=test_answers.json"],
    "shared_teacher": ["-a", "--include=*_teacher.jsonl",
                       "--include=*_teacher.jsonl.exports-reservation.json", "--exclude=*"],
}


def _stamp(path, follow_links):
    try:
        info = os.stat(path, follow_symlinks=follow_links)
    except (FileNotFoundError, NotADirectoryError):
        return None
    if stat.S_ISREG(info.st_mode):
        return [info.st_size, info.st_mtime_ns // 10**9, info.st_dev,
                info.st_ino, info.st_mtime_ns, info.st_ctime_ns]


def _snapshot(source, mode):
    files = {}
    follow_links = mode == "backup"

    def fail(error):
        raise error

    root = os.fspath(source)
    for directory, dirs, names in os.walk(root, followlinks=follow_links, onerror=fail):
        if mode == "shared_teacher":
            dirs.clear()
            names = [name for name in names if name.endswith(("_teacher.jsonl",
                                                             "_teacher.jsonl.exports-reservation.json"))]
        else:
            dirs[:] = [d for d in dirs if not d.endswith((".crsecpo-versions", ".exports.lock"))
                       and not d.startswith(".crsecpo-staging-")
                       and not (directory == os.path.join(root, "checkpoints") and d.startswith(".crsecpo-final-"))
                       and d not in {"test_answers.json", journal_backup.STORE_NAME}]
            names = [n for n in names if not n.endswith(".exports.lock") and n != "test_answers.json"
                     and not (directory == os.path.join(root, "checkpoints") and n.startswith(".") and n.endswith(".training.lock"))
                     and not (n == "stage4.lock" and directory == os.path.join(root, "eval"))]
        prefix = os.path.relpath(directory, root)
        for name in names:
            stamp = _stamp(os.path.join(directory, name), follow_links)
            if stamp is not None:
                files[name if prefix == "." else os.path.join(prefix, name)] = stamp
    return files


def _publish_active_journals(source, destination, mode, files, previous):
    managed = set()
    stores = {}

    @cache
    def symlinked_parent(path):
        if path == source or path == destination:
            return False
        return path.is_symlink() or symlinked_parent(path.parent)

    for name, stamp in files.items():
        if not name.endswith(".jsonl"):
            continue
        relative = Path(name)
        if not journal_backup.is_active_journal(relative, mode):
            continue
        local, remote = source / relative, destination / relative
        # Keep public artifact symlinks on the ordinary -L path. The chunk
        # publisher may unlink a superseded flat backup, so require real parents.
        if symlinked_parent(remote.parent):
            raise ValueError(f"Symlinked journal backup directory: {remote}")
        if stamp[0] < journal_backup.MIN_SIZE:
            # Most validation directories contain only small flat journals.
            # The enclosing mirror lock spans both full and teacher backups.
            if remote.parent not in stores:
                stores[remote.parent] = os.path.lexists(remote.parent / journal_backup.STORE_NAME)
            if not stores[remote.parent] or not journal_backup.has_chunk_backup(remote):
                continue
        with journal_backup.journal_lock(remote):
            if any((destination / part).is_symlink() for part in relative.parents):
                raise ValueError(f"Symlinked journal backup directory: {remote}")
            chunked = journal_backup.has_chunk_backup(remote)
            if local.is_symlink() or any((source / part).is_symlink() for part in relative.parents):
                if chunked:
                    raise ValueError(f"Symlinked source for committed journal backup: {local}")
                continue
            if stamp[0] < journal_backup.MIN_SIZE and not chunked:
                continue
            if not chunked or previous is None or previous.get(name) != stamp or remote.exists():
                journal_backup.publish_journal(local, remote, verify_existing=previous is None)
            managed.add(name)
            stores[remote.parent] = True
    return managed


def _seed_adapter_clones(source, destination, files=None, previous=None):
    """Prepopulate new regular files with byte-verified, independently writable CoW clones."""
    variant = re.fullmatch(r"v[0-4]_([0-9]+)", source.name)
    if variant is None or destination.name != source.name:
        return set()
    def stamp(name):
        return files.get(name) if files is not None else _stamp(source / name, False)

    def seed(name, expected, reference, *, first=False):
        if expected is None or (previous is not None and previous.get(name) == expected):
            return
        local, target = source / name, destination / name
        if os.path.lexists(target) or local.resolve() != local or target.parent.resolve() != target.parent:
            return
        candidate = local
        if reference != target and reference.resolve() == reference:
            ref = _stamp(reference, False)
            if ref is not None and ref[0] == expected[0]:
                candidate = reference
        target.parent.mkdir(parents=True, exist_ok=True)
        from .json_io import sha256
        from .sweep_storage import _clone_file
        # Interrupted scratch stays outside all published adapters and seed archives.
        with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".crsecpo-clone-") as scratch:
            staged = Path(scratch) / target.name
            if candidate.stat().st_dev == destination.stat().st_dev:
                _clone_file(candidate, staged)
                expected_hash = sha256(local)
            elif first:
                # On a different volume the first copy must cross devices. Probe
                # both operations before moving any payload to an unsupported mount.
                probe = Path(scratch) / "probe"
                probe.write_bytes(b"x")
                _clone_file(probe, probe.with_suffix(".clone"))
                os.link(probe, probe.with_suffix(".link"))
                digest = hashlib.sha256()
                with local.open("rb") as reader, staged.open("xb") as writer:
                    while block := reader.read(1024 * 1024):
                        digest.update(block)
                        writer.write(block)
                expected_hash = digest.hexdigest()
            else:
                return
            if sha256(staged) != expected_hash:
                return
            # Match the source metadata even if the clone came from a different
            # run. The ordinary rsync pass still reconciles file/directory attributes.
            if sys.platform == "darwin":
                import ctypes
                # copyfile.h: COPYFILE_METADATA (ACL, stat and extended attributes).
                copyfile = ctypes.CDLL(None, use_errno=True).copyfile
                if copyfile(os.fsencode(local), os.fsencode(staged), None, 7) != 0:
                    return
            else:
                shutil.copystat(local, staged)
            with staged.open("rb") as handle:
                os.fsync(handle.fileno())
            if _stamp(local, False) != expected:
                return
            try:
                # New names only. The private staging link disappears on exit.
                os.link(staged, target)
            except FileExistsError:
                return
            seeded.add(name)

    seeded = set()
    anchor = destination.parent / f"v0_{variant[1]}" / "checkpoints/sft/tokenizer.json"
    try:
        for arm in ("sft", "dpo", "crsecpo"):
            directory = f"checkpoints/{arm}"
            tokenizer = f"{directory}/tokenizer.json"
            current = stamp(tokenizer)
            if current is not None and (previous is None or previous.get(tokenizer) != current):
                if not anchor.is_file():
                    anchor = destination / "checkpoints/sft/tokenizer.json"
                seed(tokenizer, current, anchor, first=arm == "sft")
            for filename in ("adapter_model.safetensors", "adapter_model.bin"):
                final = f"{directory}/{filename}"
                final_stamp = stamp(final)
                if final_stamp is None or final_stamp[0] < 1024 * 1024:
                    continue
                state_path = source / directory / "trainer_state.json"
                if state_path.resolve() != state_path:
                    continue
                try:
                    state = json.loads(state_path.read_bytes())
                except (FileNotFoundError, ValueError):
                    continue
                step = state.get("global_step") if isinstance(state, dict) else None
                if type(step) is not int or step <= 0 or step != state.get("max_steps"):
                    continue
                terminal = f"{directory}/checkpoint-{step}/{filename}"
                terminal_stamp = stamp(terminal)
                if terminal_stamp is not None and terminal_stamp[0] == final_stamp[0]:
                    seed(terminal, terminal_stamp, destination / final, first=True)
                    seed(final, final_stamp, destination / terminal)
    except OSError:
        # Ordinary rsync handles unsupported mounts, non-linkable destinations and
        # files still moving during training. A failed clone needs no payload reads.
        pass
    return seeded


@contextmanager
def _rsync_options(mode, managed):
    options = ["rsync", "--exclude=" + journal_backup.STORE_NAME + "/"]
    if not managed:
        yield [*options, *FILTERS[mode]]
        return
    # A sweep can have more validation journals than fit in process arguments.
    with tempfile.NamedTemporaryFile() as filters:
        for name in sorted(managed):
            # rsync treats backslashes literally unless glob matching is active.
            pattern = name
            if any(char in name for char in "*?["):
                pattern = re.sub(r"([\\*?\[])", r"\\\1", name)
            filters.write(b"/" + os.fsencode(pattern) + b"\0")
        filters.flush()
        yield [*options, "--from0", "--exclude-from=" + filters.name, *FILTERS[mode]]


@watch("Drive synchronization", persist=False)
def mirror(mode, source, destination):
    source, destination = journal_backup.separate_trees(source, destination)
    pairs_directory = destination if mode == "shared_teacher" else destination / "pairs"
    with journal_backup.mirror_lock(pairs_directory):
        _mirror(mode, source, destination)


def _mirror(mode, source, destination):
    destination.mkdir(parents=True, exist_ok=True)
    roots = [str(source) + "/", str(destination) + "/"]

    def sync(check, files, previous):
        managed = _publish_active_journals(source, destination, mode, files, previous)
        seeded = _seed_adapter_clones(source, destination, files, previous) if mode == "backup" else set()
        if check is None:
            # A competing publication may have created a same-size, same-time
            # file in a previously empty mirror while new files were being seeded.
            check = files if any(destination.iterdir()) else ()
        with _rsync_options(mode, managed) as options:
            pending = {os.fsencode(name) for name in check if name not in managed and name not in seeded}
            if not pending:
                subprocess.run([*options, *roots], check=True)
            else:
                # Itemized >f/<f records describe already completed data transfers.
                transfer = subprocess.run([*options, "--out-format=%i %n", *roots],
                                          stdout=subprocess.PIPE, check=True)
                for line in transfer.stdout.split(b"\n"):
                    item, _, name = line.partition(b" ")
                    if len(item) in (9, 11) and item[:2] in (b">f", b"<f") and b"\\" not in name:
                        pending.discard(name)
            # Apple openrsync cannot checksum a -L source symlink.
            groups = {"--checksum": [], "--ignore-times": []}
            for name in sorted(pending):
                flag = "--ignore-times" if mode == "backup" and (source / os.fsdecode(name)).is_symlink() else "--checksum"
                groups[flag].append(name)
            for flag, names in groups.items():
                if names:
                    subprocess.run([*options, flag, "--from0", "--files-from=-", *roots],
                                   input=b"\0".join(names) + b"\0", check=True)
        if mode == "backup":
            from .aggregate_mirror import reconcile_aggregate_mirror
            reconcile_aggregate_mirror(source, destination)

    def cold_sync(snapshot=None):
        # A preexisting mirror may contain different bytes with matching size and mtime.
        if snapshot is None:
            snapshot = _snapshot(source, mode)
        sync(None, snapshot, None)

    scratch = Path(os.environ.get("CRSECPO_SWEEP_SCRATCH") or tempfile.gettempdir()).resolve()
    cache = scratch / f".crsecpo-mirror-{os.getuid()}"
    if cache.is_relative_to(source) or cache.is_relative_to(destination):
        cold_sync()
        return
    key = hashlib.sha256(os.fsencode(mode + "\0" + str(source) + "\0" + str(destination))).hexdigest()
    try:
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = cache.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            cold_sync()
            return
    except OSError:
        cold_sync()
        return

    ledger = cache / (key + ".json")
    identity = [[s.st_dev, s.st_ino] for s in (source.stat(), destination.stat())]
    try:
        previous = json.loads(ledger.read_bytes())
    except (OSError, ValueError):
        previous = {}
    # An interrupted transfer can already have changed the destination.
    # A missing or incomplete ledger always triggers content verification.
    try:
        ledger.unlink(missing_ok=True)
    except OSError:
        cold_sync()
        return
    files = _snapshot(source, mode)
    if (isinstance(previous, dict) and previous.get("roots") == identity
            and isinstance(previous.get("files"), dict)):
        ambiguous = []
        for name, stamp in files.items():
            old = previous["files"].get(name)
            if (not isinstance(old, list) or len(old) != len(stamp)
                    or (stamp != old and stamp[:2] == old[:2])):
                ambiguous.append(name)
        sync(ambiguous, files, previous["files"])
    else:
        cold_sync(files)
    # An intermediate transfer may have copied any version of a changing
    # file, including one with a different size from the initial snapshot.
    stable = {name: stamp for name, stamp in files.items()
              if _stamp(os.path.join(source, name), mode == "backup") == stamp}
    try:
        ledger.write_text(json.dumps({"roots": identity, "files": stable}, separators=(",", ":")))
    except OSError:
        pass  # The backup succeeded. A missing or partial ledger forces a cold next pass.


if __name__ == "__main__":
    try:
        if sys.argv[1] == "validate-paths":
            journal_backup.separate_trees(sys.argv[2], sys.argv[3])
        elif sys.argv[1] == "seed-restore":
            with watch("preparing local checkpoint copies for restore", persist=False):
                _seed_adapter_clones(*journal_backup.separate_trees(sys.argv[2], sys.argv[3]))
        else:
            mirror(*sys.argv[1:])
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
