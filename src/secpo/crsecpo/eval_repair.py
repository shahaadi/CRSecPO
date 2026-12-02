"""Resume and publish a held-out repair over the same verified result identities."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

from .aggregate_results import checkpoint_result_rows, copy_result_bytes, fallback_result_rows
from .eval_history import preserve_displaced
from .evaluation import _hash, _valid_result_hash, _verify_protocol
from .json_io import atomic_write_json, logical_jsonl_sha256


def _verified_results(directory):
    protocol = _verify_protocol(directory)
    path = directory / "results.jsonl"
    digest = hashlib.sha256()
    rows = checkpoint_result_rows(path, digest, allow_fallback=True)
    if rows is None:
        rows = fallback_result_rows(path, digest)
    ids = set()
    for row in rows:
        job = row["job_id"]
        if job in ids or not _valid_result_hash(row) or row["protocol_sha256"] != protocol["protocol_sha256"]:
            raise ValueError(f"Invalid repair results under {directory}")
        ids.add(job)
    if not ids:
        raise ValueError(f"Invalid repair results under {directory}")
    return ids, digest.hexdigest()


def _set_applied(path, contents):
    with tempfile.TemporaryDirectory(dir=path.parent) as temporary:
        staged = Path(temporary) / "applied.json"
        staged.write_text(contents, encoding="utf-8")
        os.replace(staged, path)


def record(config, applied):
    _set_applied(applied, config.read_text(encoding="utf-8"))


def _generation_hashes(directory):
    names = ("generation_" + _hash(label)[:16] + ".jsonl" for label in _verify_protocol(directory)["checkpoints"])
    return {name: logical_jsonl_sha256(directory / name) for name in names}


def prepare(out, config, *, fresh_grades=False, retry_unfinished_generations=False):
    stage = out.with_name(out.name + ".repair")
    receipt = stage / "repair_source.json"
    identity = {"original": copy_result_bytes(out / "results.jsonl"), "config": config.read_text()}
    if fresh_grades:
        identity["fresh_grades"] = True
    prior = json.loads(receipt.read_text()) if receipt.is_file() else None
    if prior == identity:
        return False  # Finish an existing ordinary repair with its original attempt limit.
    if retry_unfinished_generations:
        identity["source_generation_sha256"] = _generation_hashes(out)
        if prior == identity:
            return True
    if stage.exists():
        # The original is still authoritative. Only discard derived staging
        # after verifying it can be rebuilt and the source or config changed.
        _verified_results(out)
        preserve_displaced(stage, out, out)
        shutil.rmtree(stage)
    atomic_write_json(receipt, identity)
    return retry_unfinished_generations


def recover(out, applied):
    previous = out.with_name(out.name + ".replacing")
    if previous.is_dir() and not out.exists():
        previous.rename(out)
    receipt = out / "repair_source.json"
    if not previous.is_dir() and not receipt.is_file():
        return
    jobs, _ = _verified_results(out)
    source = json.loads(receipt.read_bytes()) if receipt.is_file() else None
    if previous.is_dir():
        previous_jobs, previous_hash = _verified_results(previous)
        if jobs != previous_jobs:
            raise ValueError(f"Repair job identities differ; preserved both directories under {out.parent}")
        if source is not None and (source["original"] != previous_hash or (
                "source_generation_sha256" in source and source["source_generation_sha256"] != _generation_hashes(previous))):
            raise ValueError("Repair was prepared from a different set of answers")
    if source is not None:
        _set_applied(applied, source["config"])
    if previous.is_dir():
        preserve_displaced(previous, out, out)
        shutil.rmtree(previous)
    receipt.unlink(missing_ok=True)


def publish(out, applied):
    stage = out.with_name(out.name + ".repair")
    previous = out.with_name(out.name + ".replacing")
    receipt = json.loads((stage / "repair_source.json").read_text())
    if previous.exists():
        raise ValueError(f"Recover the previous repair before publishing: {previous}")
    jobs, source_hash = _verified_results(out)
    if (receipt["original"] != source_hash or jobs != _verified_results(stage)[0]
            or ("source_generation_sha256" in receipt and receipt["source_generation_sha256"] != _generation_hashes(out))):
        raise ValueError(f"Cannot publish repair over {out}; original and stage were preserved")
    out.rename(previous)
    stage.rename(out)
    recover(out, applied)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "publish", "recover", "record", "retain-mirror"))
    parser.add_argument("out", type=Path)
    parser.add_argument("config", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fresh-grades", action="store_true")
    mode.add_argument("--retry-unfinished-generations", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        retry = prepare(args.out, args.config, fresh_grades=args.fresh_grades,
                        retry_unfinished_generations=args.retry_unfinished_generations)
        if args.retry_unfinished_generations:
            print(int(retry))
    elif args.action == "retain-mirror":
        # The remote staging tree can contain work from an interrupted runtime.
        preserve_displaced(args.out, args.config, args.config)
    else:
        {"publish": publish, "recover": recover, "record": record}[args.action](args.out, args.config)
