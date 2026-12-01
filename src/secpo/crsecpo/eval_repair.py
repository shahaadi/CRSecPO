"""Resume and publish a held-out repair over the same verified result identities."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile

from .evaluation import _valid_result_hash, _verify_protocol, read_evaluation_results
from .json_io import atomic_write_json, sha256


def _jobs(directory):
    protocol = _verify_protocol(directory)
    rows, _ = read_evaluation_results(directory / "results.jsonl")
    ids = {row["job_id"] for row in rows}
    if not rows or len(ids) != len(rows) or not all(
        _valid_result_hash(row) and row["protocol_sha256"] == protocol["protocol_sha256"] for row in rows
    ):
        raise ValueError(f"Invalid repair results under {directory}")
    return ids


def _set_applied(path, contents):
    with tempfile.TemporaryDirectory(dir=path.parent) as temporary:
        staged = Path(temporary) / "applied.json"
        staged.write_text(contents, encoding="utf-8")
        os.replace(staged, path)


def record(config, applied):
    _set_applied(applied, config.read_text(encoding="utf-8"))


def prepare(out, config, *, fresh_grades=False):
    stage = out.with_name(out.name + ".repair")
    receipt = stage / "repair_source.json"
    identity = {"original": sha256(out / "results.jsonl"), "config": config.read_text()}
    if fresh_grades:
        identity["fresh_grades"] = True
    if receipt.is_file() and json.loads(receipt.read_text()) == identity:
        return
    if stage.exists():
        # The original is still authoritative. Only discard derived staging
        # after verifying it can be rebuilt and the source or config changed.
        _jobs(out)
        shutil.rmtree(stage)
    atomic_write_json(receipt, identity)


def recover(out, applied):
    previous = out.with_name(out.name + ".replacing")
    if previous.is_dir() and not out.exists():
        previous.rename(out)
    receipt = out / "repair_source.json"
    if previous.is_dir():
        if _jobs(out) != _jobs(previous):
            raise ValueError(f"Repair job identities differ; preserved both directories under {out.parent}")
        if receipt.exists() and json.loads(receipt.read_text())["original"] != sha256(previous / "results.jsonl"):
            raise ValueError("Repair was prepared from a different set of answers")
    if receipt.is_file():
        _jobs(out)
        _set_applied(applied, json.loads(receipt.read_text())["config"])
    if previous.is_dir():
        shutil.rmtree(previous)
    receipt.unlink(missing_ok=True)


def publish(out, applied):
    stage = out.with_name(out.name + ".repair")
    previous = out.with_name(out.name + ".replacing")
    receipt = json.loads((stage / "repair_source.json").read_text())
    if previous.exists() or receipt["original"] != sha256(out / "results.jsonl") or _jobs(out) != _jobs(stage):
        raise ValueError(f"Cannot publish repair over {out}; original and stage were preserved")
    out.rename(previous)
    stage.rename(out)
    recover(out, applied)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "publish", "recover", "record"))
    parser.add_argument("out", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("--fresh-grades", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.out, args.config, fresh_grades=args.fresh_grades)
    else:
        {"publish": publish, "recover": recover, "record": record}[args.action](args.out, args.config)
