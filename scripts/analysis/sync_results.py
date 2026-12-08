"""Copy the current paper inputs concurrently and reuse verified local downloads."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from paper_inputs import VERSIONS, _plan, discover_seeds, split_directory
from pair_diagnostics import write_pair_diagnostics
from secpo.crsecpo.aggregate_results import copy_result_bytes
from secpo.crsecpo.artifact_versions import committed_version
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
    for entry in ([base_entry] if base_entry else []) + entries:
        report(index / entry["report"])
    runs = [(root/f"{v}_{seed}", ("crsecpo", "sft", "dpo")) for v in VERSIONS]
    runs.append((root/f"v0_controls_{seed}", (*VERSIONS[1:], "E-DPO")))
    for run, slots in runs:
        if not run.is_dir():
            continue
        available = []
        for slot in slots:
            available.append(report(run / "eval" / slot))
            cp = run / "checkpoints" / slot
            state = cp / "trainer_state.json"
            if state.is_file():
                files[state] = "trainer"
            for loss in (cp / "losses/optimizer_steps").glob("step-*.json"):
                files[loss] = "file"
        agg = run / "aggregate"
        if (agg / "summary.json").is_file():
            files[agg / "summary.json"] = "file"
            if (not base or not all(available)) and (agg / "aggregate_manifest.json").is_file():
                files[agg / "aggregate_manifest.json"] = "aggregate"
                files[agg / "results.jsonl"] = "results"
    for path in (root/f"selected_test_{seed}").glob("*/*/*"):
        report(path)
    return files


def transfer(root, dest, path, kind, old):
    rel = path.relative_to(root)
    if ".." in rel.parts:
        raise ValueError(f"Invalid source path: {path}")
    target = dest / rel
    before = source_stamp(path, kind)
    if before is None:
        raise FileNotFoundError(path)
    source_key = json.dumps([str(root), kind, before])
    local = stamp(target)
    local_key = json.dumps(local)
    if old and old[0] == source_key and local and (old[1] == local_key or sha256(target) == old[2]):
        return str(rel), source_key, local_key, old[2], "reused"

    if kind in ("trainer","aggregate"):
        data = json.loads(path.read_bytes())
        if kind == "trainer":
            data = {k:data[k] for k in ("global_step","max_steps")}
        else:
            data.pop("results_reference_sha256", None)
        payload = (json.dumps(data, sort_keys=True) + "\n").encode()
    else:
        payload = None

    # Adopt a verified earlier download, even when upgrading a pre-cache snapshot.
    # A cache miss needs one source read. Stage it once so changed files never
    # require a second Drive read and an interrupt leaves the old target intact.
    with stage_file(target.with_name("." + target.name + ".sync")) as tmp:
        with tmp.open("wb") as out:
            if kind == "results":
                checksum = copy_result_bytes(path, out)
            elif payload is not None:
                out.write(payload)
                checksum = hashlib.sha256(payload).hexdigest()
            else:
                with path.open("rb") as src:
                    shutil.copyfileobj(src, out, 1 << 20)
                checksum = None
        checksum = checksum or sha256(tmp)
        if source_stamp(path, kind) != before:
            raise ValueError(f"Source changed during sync: {path}. Rerun to resume.")
        same = local and local[2] == tmp.stat().st_size and sha256(target) == checksum
        # stage_file publishes its staging name on exit. The final rename below
        # occurs only after the complete payload has been checked.
    staged = target.with_name("." + target.name + ".sync")
    if same:
        staged.unlink()
    else:
        os.replace(staged, target)
    return str(rel), source_key, json.dumps(stamp(target)), checksum, "verified" if same else "copied"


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
        old = {r[0]: r[1:] for r in db.execute("SELECT path,source,local,digest FROM downloads")}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            # Discovery for one seed can overlap transfers already queued for another.
            tasks = {}
            discovery = [pool.submit(seed_files, root, seed, val_hash) for seed in seeds]
            for future in as_completed(discovery):
                for path, kind in future.result().items():
                    rel = str(path.relative_to(root))
                    if rel not in owned:
                        owned.add(rel)
                        tasks[pool.submit(transfer, root, dest, path, kind, old.get(rel))] = rel
            failure = None
            for future in as_completed(tasks):
                try:
                    rel, src, local, checksum, action = future.result()
                except Exception as exc:
                    failure = failure or exc
                    continue
                if old.get(rel) != (src, local, checksum):
                    db.execute("INSERT OR REPLACE INTO downloads VALUES (?,?,?,?)", (rel, src, local, checksum))
                counts[action] += 1
            if failure:
                raise failure
        if (release / "train.jsonl").is_file():
            metrics = dest / "paper_pair_diagnostics"
            write_pair_diagnostics(root, seeds, release, metrics)
            owned.update(p.relative_to(dest).as_posix() for p in metrics.glob("*.csv"))
        for name in previous - owned:
            path = dest / name
            if path.resolve().is_relative_to(dest) and path.is_file():
                path.unlink()
            db.execute("DELETE FROM downloads WHERE path=?", (name,))
    atomic_write_json(manifest, sorted(owned))
    pending.unlink()
    print(f"{counts['copied']} files copied, {counts['verified']} verified in place, "
          f"{counts['reused']} cache hits; {workers} workers; {len(seeds)} seeds")
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--split-dir", type=Path)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="Concurrent file operations (default 16).")
    args = parser.parse_args()
    sync(args.source, args.destination, split_directory(args.source, args.split_dir), args.workers)
