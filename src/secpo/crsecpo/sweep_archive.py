"""Export one completed prompt sweep as a verified, independently extractable tar.xz."""
from __future__ import annotations

import argparse
import errno
from functools import lru_cache
import hashlib
import lzma
import os
from pathlib import Path
import stat
import tarfile
import tempfile
from typing import NamedTuple

from .aggregate_results import read_reference, verify_reference
from .artifact_versions import _sync_directory, committed_version
from .eval_archive import (_read_input_values, _result_answers, is_validation_results, validation_input_file,
                           validation_snapshot_input_key, verify_gzip_archive, verify_reference_archive)
from .sweep_storage import _verified_final_steps
from .progress import watch


_ARMS = ("sft", "dpo", "crsecpo")


class _Entry(NamedTuple):
    mode: int
    size: int
    mtime: int
    ctime: int
    device: int
    inode: int
    uid: int
    gid: int
    link: str

    @classmethod
    def inspect(cls, status, link=""):
        return cls(status.st_mode, status.st_size, status.st_mtime_ns, status.st_ctime_ns,
                   status.st_dev, status.st_ino, status.st_uid, status.st_gid, link)

    def timestamp(self):
        seconds, nanos = divmod(abs(self.mtime), 10**9)
        return f"{'-' if self.mtime < 0 else ''}{seconds}.{nanos:09d}"


def _inventory(root, runs):
    entries = {}

    def visit(path):
        status = path.lstat()
        mode = status.st_mode
        link = ""
        if stat.S_ISLNK(mode):
            link = os.readlink(path)
            # Keep the same relative publication views after extraction. A link
            # through an unselected sibling would leave the archive incomplete.
            lexical = Path(os.path.normpath(path.parent / link))
            if Path(link).is_absolute() or not any(lexical.is_relative_to(run) for run in runs):
                raise ValueError(f"Link leaves the selected seed: {path}")
            resolved = path.resolve(strict=True)
            if not any(resolved.is_relative_to(run) for run in runs):
                raise ValueError(f"Link leaves the selected seed: {path}")
        elif not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
            raise ValueError(f"Unsupported archive member: {path}")
        entries[path.relative_to(root).as_posix()] = _Entry.inspect(status, link)
        if stat.S_ISDIR(mode):
            for child in path.iterdir():
                visit(child)

    for run in runs:
        if run.is_symlink() or not run.is_dir():
            raise ValueError(f"Missing completed run directory: {run}")
        visit(run)
    return entries


def _require_outputs(runs):
    def require(directory, *names):
        for name in names:
            if not (directory / name).is_file():
                raise ValueError(f"Missing completed sweep output: {directory / name}")

    def require_rows(member):
        if not (member.is_file() or member.with_suffix(".jsonl.gz").is_file()):
            raise ValueError(f"Missing completed sweep rows: {member}")

    base, *variants = runs
    require(base, "sweep_complete")
    for run in runs:
        require(run, "storage_finalized", "run_complete", "split_identity.json")
        for arm in (("base",) if run == base else _ARMS):
            require(run / "eval" / arm, "protocol.json", "results.jsonl", "summary.json")
    for run in variants:
        aggregate = run / "aggregate"
        require(aggregate, "aggregate_manifest.json", "summary.json")
        reference = read_reference(aggregate, committed_version(aggregate / "results.jsonl"))
        if reference is None:
            require(aggregate, "results.jsonl")
        else:
            verify_reference(reference, aggregate)
        for split in ("train", "validation"):
            for role in ("pairs", "outcomes"):
                require_rows(run / "pairs" / f"{split}_{role}.jsonl")
        frozen = run / "frozen_train"
        require(frozen, "selection_manifest.json")
        for name in ("train_pairs.jsonl", "selection_audit.jsonl"):
            require_rows(frozen / name)
        for arm in _ARMS:
            adapter = run / "checkpoints" / arm
            require(adapter, "adapter_config.json", "trainer_state.json", "training_manifest.json",
                    "tokenizer_config.json")
            token_files = ("tokenizer.json", "tokenizer.model", "spiece.model", "sentencepiece.bpe.model",
                           "vocab.txt", "vocab.json")
            if not any((adapter / name).is_file() and (adapter / name).stat().st_size for name in token_files):
                raise ValueError(f"Missing standalone tokenizer: {adapter}")
            if not any((adapter / name).is_file() and (adapter / name).stat().st_size for name in
                       ("adapter_model.safetensors", "adapter_model.bin")):
                raise ValueError(f"Missing final adapter weights: {adapter}")


def _verify_journal_dependencies(root, entries):
    # All journals from a step share its results dictionary. Keep only one step's
    # answers and the most recent shared-input payload in memory during packing.
    groups = {}
    for name in entries:
        if name.endswith(".jsonl.refs.gz"):
            path = root / name
            groups.setdefault(path.parent, []).append(path)
        elif name.endswith(("/validation_answers.json", "/validation_answers.json.gz")):
            groups.setdefault((root / name).parent, [])

    shared_inputs = lru_cache(maxsize=1)(_read_input_values)

    def load_inputs(results, key):
        return shared_inputs(validation_input_file(results, key), key)

    for directory, references in sorted(groups.items()):
        results = directory / "results.jsonl"
        if is_validation_results(results):
            key = validation_snapshot_input_key(results)
            if key is not None:
                load_inputs(results, key)
        if not references:
            continue
        try:
            dictionary = _result_answers(results)
        except FileNotFoundError as error:
            raise ValueError(f"Missing results dictionary for archived journals: {results}") from error
        for journal in references:
            # A superseded validation reference can coexist on a non-deleting
            # mirror with the verified plain encoding of exactly the same journal.
            plain = journal.with_name(journal.name.removesuffix(".refs.gz") + ".gz")
            superseded = verify_gzip_archive(plain).journal if is_validation_results(results) and plain.is_file() else None
            verify_reference_archive(journal, results=results, superseded_by=superseded,
                                     result_dictionary=dictionary, load_inputs=load_inputs)


class _HashingReader:
    def __init__(self, stream):
        self.stream = stream
        self.digest = hashlib.sha256()

    def read(self, size):
        data = self.stream.read(size)
        self.digest.update(data)
        return data


class _XZWriter:
    """Concatenated standard XZ streams decode to a single ordinary tar."""
    def __init__(self, output):
        self.output = output
        self.compressor = lzma.LZMACompressor(filters=[
            {"id": lzma.FILTER_LZMA2, "preset": 1, "dict_size": 16 * 1024**2}])

    def write(self, data):
        self.output.write(self.compressor.compress(data))
        return len(data)

    def finish(self):
        self.output.write(self.compressor.flush())

    def start_dense_files(self):
        self.finish()
        # Large model and optimizer tensors get little benefit from searching
        # 16 MiB of earlier data for matches. Keep the wide window for tokenizers.
        self.compressor = lzma.LZMACompressor(filters=[
            {"id": lzma.FILTER_LZMA2, "preset": 0, "dict_size": 4096, "depth": 1, "nice_len": 8}])


def _write_archive(staged, root, entries):
    hashes = {}
    # Directory headers come first. Group tokenizer files by size before
    # ordinary entries so identical files can fit in the same XZ dictionary.
    def order(name):
        entry = entries[name]
        if stat.S_ISDIR(entry.mode):
            return 0, 0, name
        if stat.S_ISREG(entry.mode) and Path(name).name == "tokenizer.json":
            return 1, entry.size, name
        if entry.size >= 1024**2 and name.endswith((".safetensors", ".bin", ".pt", ".pth", ".gz", ".xz", ".zip")):
            return 3, 0, name
        return 2, 0, name

    with staged.open("wb") as output:
        encoded = _XZWriter(output)
        dense = False
        with tarfile.open(fileobj=encoded, mode="w|") as archive:
            for section, _, name in sorted(map(order, entries)):
                if section == 3 and not dense:
                    encoded.start_dense_files()
                    dense = True
                entry = entries[name]
                member = tarfile.TarInfo(name)
                member.mode = stat.S_IMODE(entry.mode)
                member.mtime = entry.mtime / 10**9
                member.uid, member.gid = entry.uid, entry.gid
                member.pax_headers["mtime"] = entry.timestamp()
                if stat.S_ISREG(entry.mode):
                    # Always store ordinary files, even if the source uses hardlinks.
                    member.size = entry.size
                    fd = os.open(root / name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
                    with os.fdopen(fd, "rb") as source:
                        if _Entry.inspect(os.fstat(fd)) != entry:
                            raise ValueError(f"Sweep member changed before archival: {name}")
                        reader = _HashingReader(source)
                        archive.addfile(member, reader)
                        hashes[name] = reader.digest.digest()
                else:
                    member.type = tarfile.SYMTYPE if entry.link else tarfile.DIRTYPE
                    member.linkname = entry.link
                    archive.addfile(member)
        encoded.finish()
    return hashes


def _verify_archive(staged, entries, hashes):
    pending = set(entries)
    with lzma.open(staged, "rb") as decoded, tarfile.open(fileobj=decoded, mode="r|") as archive:
        for member in archive:
            if member.name not in pending:
                raise ValueError(f"Unexpected archive member: {member.name}")
            pending.remove(member.name)
            entry = entries[member.name]
            if (member.mode != stat.S_IMODE(entry.mode) or member.pax_headers.get("mtime") != entry.timestamp()
                    or (member.uid, member.gid) != (entry.uid, entry.gid)):
                raise ValueError(f"Archive metadata differs from the source: {member.name}")
            if stat.S_ISREG(entry.mode):
                if member.type == tarfile.REGTYPE and member.size == entry.size:
                    with archive.extractfile(member) as source:
                        if hashlib.file_digest(source, "sha256").digest() == hashes[member.name]:
                            continue
            elif entry.link:
                if member.issym() and member.linkname == entry.link:
                    continue
            elif member.isdir():
                continue
            raise ValueError(f"Archive differs from the source: {member.name}")
        # tar ends before the XZ trailer. Consume it so truncation and CRC
        # failures cannot be hidden by a complete final tar member.
        while decoded.read(1024**2):
            pass
    if pending:
        raise ValueError(f"Archive is missing a source member: {min(pending)}")


def _publish(staged, output):
    try:
        os.link(staged, output)
    except OSError as error:
        if error.errno in (errno.EPERM, errno.EACCES, errno.ENOTSUP, errno.ENOSYS, errno.EXDEV):
            raise OSError(f"Cannot publish atomically at {output}. Choose a local output path on a filesystem "
                          "with hard-link support, then transfer the verified archive.") from error
        raise


def pack_sweep(root, seed, output):
    if type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError("Seed must be an integer in [0, 2^31)")
    root = Path(root).resolve(strict=True)
    original_runs = [root / f"{label}_{seed}" for label in ("base", "v0", "v1", "v2", "v3", "v4")]

    def selected_runs():
        optional = (root / f"{name}_{seed}" for name in ("v0_controls", "v2_controls", "checkpoint_validation"))
        return original_runs + [path for path in optional if os.path.lexists(path)]

    runs = selected_runs()
    output = Path(output)
    output = output.parent.resolve(strict=True) / output.name
    if any(output.is_relative_to(run) for run in runs) or os.path.lexists(output):
        raise ValueError(f"Use a new archive path outside the selected runs: {output}")
    with tempfile.TemporaryDirectory(prefix=".crsecpo-pack-", dir=output.parent) as scratch:
        staged = Path(scratch) / "seed.tar.xz"
        staged.touch()
        probe = staged.with_name("publish-check")
        _publish(staged, probe)
        probe.unlink()
        # Progress must stay outside the trees whose immutability is being verified.
        with watch("checking seed export inputs", persist=False):
            entries = _inventory(root, runs)
            _require_outputs(original_runs)
            _verify_journal_dependencies(root, entries)
        with watch(f"writing {len(entries)} archive members for seed {seed}", persist=False):
            hashes = _write_archive(staged, root, entries)
        with watch(f"verifying the completed archive for seed {seed}", persist=False):
            for run in original_runs[1:]:
                _verified_final_steps(run, hash_adapter_file=lambda path: hashes[path.relative_to(root).as_posix()].hex())
            _verify_archive(staged, entries, hashes)
            if runs != selected_runs() or entries != _inventory(root, runs):
                raise ValueError("Sweep changed while the archive was being written")
        with staged.open("rb") as handle:
            os.fsync(handle.fileno())
        _publish(staged, output)
        _sync_directory(output.parent)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory containing the completed original sweep and its additional seed outputs")
    parser.add_argument("seed", type=int)
    parser.add_argument("output", type=Path, help="New .tar.xz path outside the selected runs")
    args = parser.parse_args()
    os.environ.setdefault("CRSECPO_PROGRESS", "1")
    print(pack_sweep(args.root, args.seed, args.output))


if __name__ == "__main__":
    main()
