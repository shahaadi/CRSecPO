"""Copy the current paper inputs concurrently and reuse verified local downloads."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing, nullcontext
import errno
import fcntl
import hashlib
import gzip
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
import sqlite3
import stat
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from paper_inputs import VERSIONS, _classify, _plan, discover_seeds, split_directory
from pair_diagnostics import write_pair_diagnostics, _release
from secpo.crsecpo.aggregate_results import copy_result_bytes
from secpo.crsecpo.artifact_versions import committed_version, version_fingerprint
from secpo.crsecpo.journal_backup import manifest_path
from secpo.crsecpo.json_io import atomic_write_json, sha256, stage_file

DEFAULT_WORKERS = 16
PLANS = ("checkpoint_plan.json", "final_checkpoint_plan.json", "base_checkpoint_plan.json",
         "v0_checkpoint_plan.json", "v0_final_checkpoint_plan.json")


def stamp(path):
    try:
        s = path.stat()
    except FileNotFoundError:
        return None
    return stat_key(s)


def stat_key(s):
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def source_stamp(path, kind):
    if kind != "results":
        return stamp(path)
    version = committed_version(path)
    if version:
        # The publication name pins the verified logical bytes, including archived forms.
        return ["version", version.name]
    if path.parent.name == "aggregate":
        return ["aggregate", stamp(path.parent / "aggregate_manifest.json"),
                stamp(path.parent / "results.refs.json"), stamp(path), stamp(path.with_suffix(".jsonl.gz")),
                stamp(manifest_path(path)), stamp(path.with_suffix(".jsonl.refs.gz"))]
    for candidate in (manifest_path(path), path, path.with_suffix(".jsonl.gz"), path.with_suffix(".jsonl.refs.gz")):
        identity = stamp(candidate)
        if identity:
            return [candidate.name, identity]
    raise FileNotFoundError(path)


def seed_files(root, seed, release_hash):
    files = {}
    def report(path):
        if not (path / "summary.json").is_file():
            return False
        files[path / "results.jsonl"] = "results"
        files[path / "protocol.json"] = files[path / "summary.json"] = "file"
        return True

    base = report(root / f"base_{seed}/eval/base")
    index = root / f"checkpoint_validation_{seed}"
    base_entry, entries = _plan(index, seed, release_hash)
    for name in PLANS:
        if (index / name).is_file():
            files[index / name] = "file"
    if base_entry:
        report(index / base_entry["report"])
    exports = {entry["checkpoint"] for entry in entries}
    for entry in entries:
        checkpoint = entry["checkpoint"]
        arm = _classify(seed, checkpoint)
        if arm is None:
            continue
        report(index / entry["report"])
        slot = Path(checkpoint).parent
        if arm[3] and not entry["final_plan"] and str(slot) not in exports:
            state = root / slot / "trainer_state.json"
            if state.is_file():
                files[state] = "trainer"
    runs = [(root/f"{v}_{seed}", ("crsecpo", "sft", "dpo")) for v in VERSIONS]
    runs.append((root/f"v0_controls_{seed}", (*VERSIONS[1:], "E-DPO")))
    for run, slots in runs:
        if not run.is_dir():
            continue
        missing = set() if base else {"base"}
        for slot in slots:
            if not report(run / "eval" / slot):
                missing.add(slot)
            cp = run / "checkpoints" / slot
            for loss in (cp / "losses/optimizer_steps").glob("step-*.json"):
                files[loss] = "file"
        if run.name == f"v0_controls_{seed}":
            continue
        agg = run / "aggregate"
        if (agg / "summary.json").is_file():
            files[agg / "summary.json"] = "file"
            meta = agg / "aggregate_manifest.json"
            if missing and meta.is_file() and missing.intersection(json.loads(meta.read_bytes())["checkpoints"]):
                files[meta] = "aggregate"
                files[agg / "results.jsonl"] = "results"
    for path in (root/f"selected_test_{seed}").glob("*/*/*"):
        report(path)
    return files


def copy_hashed(src, out):
    digest = hashlib.sha256()
    while block := src.read(1 << 20):
        out.write(block)
        digest.update(block)
    return digest.hexdigest()


def write_member(path, kind, tmp):
    if kind in ("trainer","aggregate"):
        data = json.loads(path.read_bytes())
        if kind == "trainer":
            data = {k:data[k] for k in ("global_step","max_steps")}
        else:
            data.pop("results_reference_sha256", None)
        payload = (json.dumps(data, sort_keys=True) + "\n").encode()
    else:
        payload = None

    with tmp.open("wb") as out:
        if kind == "results":
            checksum = copy_result_bytes(path, out)
        elif payload is not None:
            out.write(payload)
            checksum = hashlib.sha256(payload).hexdigest()
        else:
            with path.open("rb") as src:
                checksum = copy_hashed(src, out)
    return checksum


def transfer(root, dest, path, kind, old, *, fresh=False):
    rel = path.relative_to(root)
    if ".." in rel.parts:
        raise ValueError(f"Invalid source path: {path}")
    target = dest / rel
    before = source_stamp(path, kind)
    if before is None:
        raise FileNotFoundError(path)
    source_key = json.dumps([str(root), kind, before])
    if fresh:
        checksum = write_member(path, kind, target)
        if source_stamp(path, kind) != before:
            raise ValueError(f"Source changed during sync: {path}. Rerun to resume.")
        return str(rel), source_key, json.dumps(stamp(target)), checksum, "copied"
    local = stamp(target)
    local_key = json.dumps(local)
    if old and old[0] == source_key and local and (old[1] == local_key or sha256(target) == old[2]):
        return str(rel), source_key, local_key, old[2], "reused"

    # Prior tool versions lack cache entries. An immutable individual report
    # binds the result and summary hashes. Match the local payload to that pin
    # before requesting a remote result stream.
    if local and kind == "results" and before[0] == "version" and path.parent.name != "aggregate":
        digest = sha256(target)
        summary = path.parent / (path.name + ".crsecpo-versions") / before[1] / "summary.json"
        fingerprint = version_fingerprint({"results.jsonl":bytes.fromhex(digest),
                                           "summary.json":bytes.fromhex(sha256(summary))})
        if fingerprint == before[1].split("-", 1)[0] and source_stamp(path, kind) == before:
            return str(rel), source_key, local_key, digest, "verified"

    # Adopt a verified earlier download, even when upgrading a pre-cache snapshot.
    # A cache miss needs one source read. Stage it once so changed files never
    # require a second Drive read and an interrupt leaves the old target intact.
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as work:
        tmp = Path(work) / target.name
        checksum = write_member(path, kind, tmp)
        if source_stamp(path, kind) != before:
            raise ValueError(f"Source changed during sync: {path}. Rerun to resume.")
        same = local and local[2] == tmp.stat().st_size and sha256(target) == checksum
        if not same:
            os.replace(tmp, target)
    return str(rel), source_key, json.dumps(stamp(target)), checksum, "verified" if same else "copied"


def new_folder_batches(root, dest, files):
    """Group the manifest by its outermost missing destination directory.

    A complete result tree travels as one folder. Mixed source trees use the same
    operation with only their requested members. No recursive Drive listing is needed.
    """
    batches = defaultdict(dict)
    missing = {root: None}

    def outermost(parent):
        if parent not in missing:
            group = outermost(parent.parent)
            if group is None and not (dest / parent.relative_to(root)).is_dir():
                group = parent
            missing[parent] = group
        return missing[parent]

    for path, kind in files.items():
        batches[outermost(path.parent)][path] = kind
    return batches


def transfer_directory(root, staging, directory, members):
    """Copy a fresh ordinary results folder or the current immutable report directory."""
    target = staging / directory.relative_to(root)
    anchor = directory / "results.jsonl"
    version = committed_version(anchor) if anchor in members else None
    source = version or directory
    names = {path.name for path in members}
    if version:
        names = {"results.jsonl", "summary.json"}
    compressed = (names - {anchor.name}) | {"results.jsonl.gz"}
    source_stats = {}
    digests = {}

    class MixedFolder(Exception):
        pass

    def check_layout(folder, entries):
        # copytree supplies its own directory listing. Decide before opening
        # any payload and avoid a separate preflight walk on the Drive mount.
        if Path(folder) != source:
            raise ValueError(f"Expected a regular file inside {source}: {folder}")
        listed = set(entries)
        if listed != names and not (anchor in members and listed == compressed):
            raise MixedFolder
        return ()

    def copy_file(src, dst):
        path = Path(src)
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise MixedFolder from exc
            raise
        with os.fdopen(fd, "rb") as raw:
            info = os.fstat(raw.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise MixedFolder
            source_stats[path.name] = stat_key(info)
            archived = path.name == "results.jsonl.gz"
            reader = gzip.GzipFile(fileobj=raw, mode="rb") if archived else nullcontext(raw)
            output = target / anchor.name if archived else Path(dst)
            with reader as src_stream, output.open("wb") as out:
                digests[output.name] = copy_hashed(src_stream, out)

    mode = stat.S_IMODE(target.stat().st_mode)
    try:
        shutil.copytree(source, target, dirs_exist_ok=True, copy_function=copy_file, ignore=check_layout)
    except MixedFolder:
        return [transfer(root, staging, p, kind, None, fresh=True) for p, kind in members.items()]
    finally:
        target.chmod(mode)
    archived = "results.jsonl.gz" in source_stats
    # A version pins both logical members together. Verify on local disk so the
    # summary never needs a second Drive download to authenticate results.jsonl.
    if version:
        fingerprint = version_fingerprint({n: bytes.fromhex(v) for n, v in digests.items()})
        if fingerprint != version.name.split("-", 1)[0] or committed_version(anchor) != version:
            raise ValueError(f"Changed or corrupt report version at {source}")
    elif any(stamp(source / n) != value for n, value in source_stats.items()):
        raise ValueError(f"Source changed during folder sync: {source}. Rerun to resume.")
    rows = []
    for path, kind in members.items():
        name = path.name
        if name not in digests:
            rows.append(transfer(root, staging, path, kind, None, fresh=True))
            continue
        stored = "results.jsonl.gz" if path == anchor and archived else name
        before = source_stats[stored]
        if path == anchor:
            before = ["version", version.name] if version else [stored, before]
            if not version and source_stamp(anchor, kind) != before:
                raise ValueError(f"Result publication changed during sync: {anchor}")
        rows.append((str(path.relative_to(root)), json.dumps([str(root), kind, before]),
                     json.dumps(stamp(target / name)), digests[name], "copied"))
    return rows


def recover_folders(staging, dest):
    """Adopt interrupted folder transfers before the ordinary per-file cache check."""
    for item in staging.iterdir():
        target = dest / item.name
        if not target.exists():
            item.rename(target)
        elif item.is_dir() and target.is_dir():
            recover_folders(item, target)
        elif item.is_file() and target.is_file():
            item.unlink()  # The published copy takes precedence and will be checked.
        else:
            raise ValueError(f"Cannot recover staged result {item} into {target}")
    staging.rmdir()


def pair_signature(root, seed, release_key):
    """Track the published inputs consumed by the pair tables, without walking weight directories."""
    entries = {}
    def track(path):
        entries[str(path.relative_to(root))] = stamp(path)

    for donor in VERSIONS:
        run = root / f"{donor}_{seed}"
        if not run.is_dir():
            continue
        track(run / "split_identity.json")
        for method in ("sft", "dpo", "crsecpo"):
            track(run / "checkpoints" / method / "training_manifest.json")
        for folder in (run / "frozen_train", run / "pairs"):
            if not folder.is_dir():
                continue
            for item in folder.iterdir():
                if item.name.endswith(".crsecpo-versions"):
                    track(item / "current")
                elif item.name == ".crsecpo-journal-chunks":
                    for manifest in item.glob("*/manifest.json"):
                        track(manifest)
                elif item.name.startswith(("train_", "validation_", "selection_")):
                    # Frozen compact exports pin referenced answer and candidate content.
                    track(item)
    slots = [root/f"v0_{seed}/checkpoints"/s for s in ("dpo", "crsecpo")]
    slots += [root/f"v0_controls_{seed}/checkpoints"/s for s in (*VERSIONS[1:], "E-DPO")]
    for slot in slots:
        if slot.is_dir():
            track(slot / "training_manifest.json")
            for item in (slot / "losses/validation_batches").glob("step-*/pass-*.jsonl*"):
                track(item)
    return hashlib.sha256(json.dumps([str(root), release_key, entries], sort_keys=True).encode()).hexdigest()


def pair_outputs(root, seed, release, releases, key, old):
    fingerprint = pair_signature(root, seed, key)
    if old and old[0] == fingerprint:
        return fingerprint, json.loads(old[1]), True
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        write_pair_diagnostics(root, [seed], release, folder, releases=releases)
        tables = {p.name:p.read_text() for p in folder.glob("*.csv")}
    if pair_signature(root, seed, key) != fingerprint:
        raise ValueError(f"Pair evidence changed for seed {seed}; rerun to resume")
    return fingerprint, tables, False


def sync_pair_outputs(root, dest, seeds, release, workers, db):
    db.execute("CREATE TABLE IF NOT EXISTS diagnostics (seed TEXT PRIMARY KEY, fingerprint TEXT, tables TEXT)")
    old = {seed:(fp,tables) for seed,fp,tables in db.execute("SELECT * FROM diagnostics")}
    releases = {split:_release(release, split) for split in ("train", "validation")}
    key = [sha256(Path(__file__).with_name("pair_diagnostics.py")), *(v[1] for v in releases.values())]
    with ThreadPoolExecutor(max_workers=min(workers, len(seeds))) as pool:
        jobs = {s:pool.submit(pair_outputs, root,s,release,releases,key,old.get(s)) for s in seeds}
        combined = {}
        hits = 0
        for seed, job in jobs.items():
            fingerprint, tables, reused = job.result()
            hits += reused
            if not reused:
                # Missing or invalid referenced evidence can reappear without a change
                # to its expected digest. Retry incomplete diagnostics next time.
                if len(tables["pair_diagnostics_status.csv"].splitlines()) == 1:
                    db.execute("INSERT OR REPLACE INTO diagnostics VALUES (?,?,?)",
                               (seed,fingerprint,json.dumps(tables)))
                else:
                    db.execute("DELETE FROM diagnostics WHERE seed=?", (seed,))
            for name, table in tables.items():
                header, _, rows = table.partition("\n")
                combined.setdefault(name, [header+"\n"]).append(rows)
    outputs = set()
    for name, parts in combined.items():
        path = dest / "paper_pair_diagnostics" / name
        data = "".join(parts).encode()
        if not path.is_file() or path.read_bytes() != data:
            with stage_file(path) as tmp:
                tmp.write_bytes(data)
        outputs.add(str(path.relative_to(dest)))
    print(f"Pair diagnostics: {hits}/{len(seeds)} seeds reused")
    return outputs


def sync(source, dest, release, workers=DEFAULT_WORKERS):
    root, dest = source.resolve(strict=True), dest.resolve()
    if workers < 1 or dest.is_relative_to(root) or root.is_relative_to(dest):
        raise ValueError("Use separate source and destination directories and at least one worker")
    seeds = discover_seeds(root)
    if not seeds:
        raise ValueError(f"No sweep seeds in {root}")
    dest.mkdir(parents=True, exist_ok=True)
    fd = os.open(dest, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        return _sync(root, dest, release, seeds, workers)
    finally:
        os.close(fd)


def _sync(root, dest, release, seeds, workers):
    manifest = dest / "paper_result_files.json"
    pending = dest / ".paper_sync_pending"
    previous = set(json.loads(manifest.read_text())) if manifest.is_file() else set()
    if any(dest.iterdir()) and not manifest.exists() and not pending.exists():
        raise ValueError("Choose an empty destination for the first results-only sync")
    pending.touch()
    val_hash = sha256(release / "validation.jsonl")
    owned = set()
    counts = Counter()
    with closing(sqlite3.connect(dest / ".paper_sync.sqlite", isolation_level=None)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=NORMAL")
        db.execute("CREATE TABLE IF NOT EXISTS downloads (path TEXT PRIMARY KEY, source TEXT, local TEXT, digest TEXT)")
        db.execute("CREATE TABLE IF NOT EXISTS planned (path TEXT PRIMARY KEY)")
        previous.update(r[0] for r in db.execute("SELECT path FROM planned"))
        previous.update(r[0] for r in db.execute("SELECT path FROM downloads"))
        old = {r[0]: r[1:] for r in db.execute("SELECT path,source,local,digest FROM downloads")}
        staging = dest / ".paper_sync_staging"
        if staging.is_dir():
            recover_folders(staging, dest)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            remaining = Counter()
            published = 0
            # Discovery for one seed can overlap transfers already queued for another.
            tasks = {}
            discovery = [pool.submit(seed_files, root, seed, val_hash) for seed in seeds]
            for future in as_completed(discovery):
                files = future.result()
                # Remember newly owned paths before their first write. A stopped
                # sync can then clean up a report later withdrawn at the source.
                new = [str(p.relative_to(root)) for p in files if str(p.relative_to(root)) not in previous]
                if new:
                    db.execute("BEGIN")
                    db.executemany("INSERT OR IGNORE INTO planned VALUES (?)", ((p,) for p in new))
                    db.commit()
                owned.update(str(p.relative_to(root)) for p in files)
                for folder, members in new_folder_batches(root, dest, files).items():
                    if folder is None:
                        for path, kind in members.items():
                            rel = str(path.relative_to(root))
                            tasks[pool.submit(transfer, root, dest, path, kind, old.get(rel))] = (None, False)
                        continue
                    for parent in {p.parent for p in members}:
                        (staging / parent.relative_to(root)).mkdir(parents=True, exist_ok=True)
                    remaining[folder] = len(members)
                    by_parent = defaultdict(dict)
                    for path, kind in members.items():
                        by_parent[path.parent][path] = kind
                    for directory, group in by_parent.items():
                        is_report = set(p.name for p in group) == {"results.jsonl", "summary.json", "protocol.json"}
                        if is_report or directory.name == "optimizer_steps":
                            job = pool.submit(transfer_directory, root, staging, directory, group)
                            tasks[job] = (folder, True)
                        else:
                            for path, kind in group.items():
                                job = pool.submit(transfer, root, staging, path, kind, None, fresh=True)
                                tasks[job] = (folder, False)
            failure = None
            for future in as_completed(tasks):
                folder, batch = tasks[future]
                try:
                    result = future.result()
                except Exception as exc:
                    failure = failure or exc
                    continue
                rows = result if batch else [result]
                changed = []
                for rel, src, local, checksum, action in rows:
                    if old.get(rel) != (src, local, checksum):
                        changed.append((rel, src, local, checksum))
                    counts[action] += 1
                if changed:
                    with db:
                        db.execute("BEGIN")
                        db.executemany("INSERT OR REPLACE INTO downloads VALUES (?,?,?,?)", changed)
                if folder is not None:
                    remaining[folder] -= len(rows)
                    if not remaining[folder]:
                        relative = folder.relative_to(root)
                        (staging / relative).rename(dest / relative)
                        published += 1
            if failure:
                raise failure
        if staging.is_dir():
            recover_folders(staging, dest)  # Remove empty staging ancestors.
        if (release / "train.jsonl").is_file():
            owned.update(sync_pair_outputs(root, dest, seeds, release, workers, db))
        for name in previous - owned:
            path = dest / name
            if path.resolve().is_relative_to(dest) and path.is_file():
                path.unlink()
            db.execute("DELETE FROM downloads WHERE path=?", (name,))
            db.execute("DELETE FROM planned WHERE path=?", (name,))
    if not manifest.exists() or set(json.loads(manifest.read_text())) != owned:
        atomic_write_json(manifest, sorted(owned))
    pending.unlink()
    print(f"{counts['copied']} files copied, {counts['verified']} verified in place, "
          f"{counts['reused']} cache hits; {published} folders published; {workers} workers; {len(seeds)} seeds")
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--split-dir", type=Path)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="Concurrent file operations (default 16).")
    args = parser.parse_args()
    sync(args.source, args.destination, split_directory(args.source, args.split_dir), args.workers)
