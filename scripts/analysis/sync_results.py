"""Copy only the current publications and small inputs consumed by the paper scripts."""
import argparse
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from paper_inputs import VERSIONS, _plan, discover_seeds, split_directory
from pair_diagnostics import write_pair_diagnostics
from secpo.crsecpo.aggregate_results import copy_result_bytes
from secpo.crsecpo.json_io import atomic_write_json, sha256, stage_file


def sync(source, dest, release):
    root, dest = source.resolve(strict=True), dest.resolve()
    if dest.is_relative_to(root) or root.is_relative_to(dest):
        raise ValueError("Source and destination must be separate directories")
    seeds = discover_seeds(root)
    if not seeds:
        raise ValueError(f"No sweep seeds in {root}")
    owned = set()
    manifest = dest / "paper_result_files.json"
    previous = set(json.loads(manifest.read_text())) if manifest.is_file() else set()
    if dest.exists() and any(dest.iterdir()) and not manifest.exists() and not (dest / ".paper_sync_pending").exists():
        raise ValueError("Choose an empty destination for the first results-only sync")
    dest.mkdir(parents=True, exist_ok=True)

    (dest / ".paper_sync_pending").touch()

    def write(path, *, logical=False):
        if not path.is_relative_to(root) or ".." in path.relative_to(root).parts:
            raise ValueError(f"Invalid report path: {path}")
        relative = path.relative_to(root)
        if relative.as_posix() in owned:
            return
        with stage_file(dest / relative) as tmp:
            if logical:
                with tmp.open("wb") as stream:
                    copy_result_bytes(path, stream)
            else:
                shutil.copyfile(path, tmp)
        owned.add(relative.as_posix())

    def report(path):
        if (path / "summary.json").is_file():
            write(path / "results.jsonl", logical=True)
            write(path / "protocol.json")
            write(path / "summary.json")

    val_hash = sha256(release / "validation.jsonl")
    for seed in seeds:
        base = root / f"base_{seed}"
        report(base / "eval/base")
        index = root / f"checkpoint_validation_{seed}"
        base_entry, entries = _plan(index, seed, val_hash)
        for name in ("checkpoint_plan.json", "final_checkpoint_plan.json", "base_checkpoint_plan.json",
                     "v0_checkpoint_plan.json", "v0_final_checkpoint_plan.json"):
            if (index / name).is_file():
                write(index / name)
        for entry in ([base_entry] if base_entry else []) + entries:
            report(index / entry["report"])
        if (base / "split_identity.json").is_file():
            write(base / "split_identity.json")
        runs = [(root/f"{v}_{seed}", ("crsecpo", "sft", "dpo")) for v in VERSIONS]
        runs.append((root/f"v0_controls_{seed}", (*VERSIONS[1:], "E-DPO")))
        for run, slots in runs:
            if (run / "aggregate/summary.json").is_file():
                write(run / "aggregate/summary.json")
                meta = run / "aggregate/aggregate_manifest.json"
                missing = any(not (run/"eval"/slot/"summary.json").is_file() for slot in slots)
                if meta.is_file() and (missing or not (base/"eval/base/summary.json").is_file()):
                    rel = meta.relative_to(root)
                    data = json.loads(meta.read_bytes())
                    # The snapshot holds the verified materialized rows, not a source descriptor.
                    data.pop("results_reference_sha256", None)
                    atomic_write_json(dest / rel, data)
                    owned.add(rel.as_posix())
                    write(run / "aggregate/results.jsonl", logical=True)
            for slot in slots:
                report(run / "eval" / slot)
                cp = run / "checkpoints" / slot
                if (cp / "trainer_state.json").is_file():
                    state_path = cp / "trainer_state.json"
                    trainer = json.loads(state_path.read_bytes())
                    rel = state_path.relative_to(root)
                    atomic_write_json(dest / rel, {k:trainer[k] for k in ("global_step","max_steps")})
                    owned.add(rel.as_posix())
                for loss in (cp / "losses/optimizer_steps").glob("step-*.json"):
                    write(loss)
        for path in (root/f"selected_test_{seed}").glob("*/*/*"):
            report(path)

    if (release / "train.jsonl").is_file():
        metrics = dest / "paper_pair_diagnostics"
        write_pair_diagnostics(root, seeds, release, metrics)
        owned.update(p.relative_to(dest).as_posix() for p in metrics.glob("*.csv"))
    for name in previous - owned:
        path = dest / name
        if path.resolve().is_relative_to(dest) and path.is_file():
            path.unlink()
    atomic_write_json(manifest, sorted(owned))
    (dest / ".paper_sync_pending").unlink()
    print(f"Synced {len(owned)} result and metadata files for {len(seeds)} seeds to {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--split-dir", type=Path)
    args = parser.parse_args()
    sync(args.source, args.destination, split_directory(args.source, args.split_dir))
