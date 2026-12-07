"""Verify the native runs and plan reference-only controls on the original v0 pairs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess

from .collection_exports import collection_export_sha256
from .json_io import atomic_write_json, sha256
from .progress import report, watch
from .prompts import prompt_variant

VARIANTS = ("v1", "v2", "v3", "v4")
E_DPO = "E-DPO"
CONTROL_ARMS = (*VARIANTS, E_DPO)
METHODS = ("sft", "dpo", "crsecpo")


def verify_originals(root, seed, split_dir, *, edpo_only=False):
    from .sweep_storage import _final_arm_complete, _verified_final_steps

    root, split_dir = Path(root), Path(split_dir)
    base = root / f"base_{seed}"
    if not edpo_only and not (base / "sweep_complete").is_file():
        raise ValueError(f"Original sweep {seed} is not complete")
    splits = {split: sha256(split_dir / f"{split}.jsonl") for split in ("train", "validation", "test")}
    manifests = {}
    names = ("v0",) if edpo_only else ("base", "v0", *VARIANTS)
    for name in names:
        run = root / f"{name}_{seed}"
        report(run, "verifying saved training and evaluation for v0-pair controls")
        if not edpo_only and not all((run / marker).is_file() for marker in ("run_complete", "storage_finalized")):
            raise ValueError(f"Missing original completion or archival receipt: {run}")
        if json.loads((run / "split_identity.json").read_bytes()) != {
                "schema_version": "crsecpo-separate-validation-v1", "sha256": splits}:
            raise ValueError(f"Candidate split hashes differ from the original run: {run}")
        if name == "base":
            if not (run / "eval/base/protocol.json").is_file():
                raise ValueError(f"Missing original base evaluation: {run}")
            continue
        if not edpo_only:
            _verified_final_steps(run)
        manifests[name] = {}
        for method in (("dpo",) if edpo_only else METHODS):
            arm = run / "checkpoints" / method
            path = arm / "training_manifest.json"
            manifest = json.loads(path.read_bytes())
            checksum = sha256(path)
            protocol = json.loads((run / "eval" / method / "protocol.json").read_bytes())
            evaluated = protocol["checkpoints"][method]["backend_identity"]
            if (manifest.get("method") != method or manifest.get("seed") != seed
                    or manifest["training_config"].get("seed") != seed or not _final_arm_complete(arm)
                    or evaluated.get("training_manifest_sha256") != checksum):
                raise ValueError(f"Missing or incomplete original model: {arm}")
            manifests[name][method] = (manifest, checksum)
    return manifests


def _bind_plan(output, durable_output, filename, plan, checkpoint_names):
    binding = output / filename
    if durable_output:
        remote = Path(durable_output) / filename
        if remote != binding and remote.is_file() and json.loads(remote.read_bytes()) != plan:
            raise ValueError("Drive control outputs are bound to a different original sweep")
    if binding.is_file():
        if json.loads(binding.read_bytes()) != plan:
            raise ValueError("Saved reference controls are bound to a different original sweep")
    else:
        if any((output / "checkpoints" / name).exists() for name in checkpoint_names):
            raise ValueError("Existing control checkpoints have no input binding")
        atomic_write_json(binding, plan)


def _verify_control_mirror(output, durable, active):
    """Prevent a stale local tree from replacing published control identities."""
    if output == durable or not durable.is_dir():
        return
    files = [(Path(name), False) for name in ("split_identity.json", "controls_identity.json", "E-DPO_identity.json")]
    for arm in CONTROL_ARMS:
        directory = Path("checkpoints") / arm
        members = ["training_manifest.json", "trainer_state.json"]
        if (durable / directory / "trainer_state.json").is_file():
            members.extend(("adapter_config.json", "adapter_model.bin", "adapter_model.safetensors"))
        files.extend((directory / member, arm in active) for member in members)
    for relative, required in files:
        local, saved = output / relative, durable / relative
        # An inactive arm absent locally will not be copied by the additive mirror.
        if saved.is_file() and (required or local.is_file()):
            if not local.is_file() or sha256(local) != sha256(saved):
                raise ValueError(f"Local control artifact differs from Drive: {relative}. "
                                 "Use an empty SWEEP_LOCAL_ROOT to restore the saved controls.")


def make_plan(root, seed, split_dir, output, *, durable_output=None, cache=None, edpo_only=False):
    """Expose only the v0 corpus and write configs/identity only under the new run."""
    root, split_dir, output = map(lambda path: Path(path).resolve(), (root, split_dir, output))
    durable = Path(durable_output).resolve() if durable_output else output
    if output.name != f"v0_controls_{seed}" or durable in (root, *root.parents) or any(
            root / f"{name}_{seed}" in (target, *target.parents)
            for target in (output, durable) for name in ("base", "v0", *VARIANTS)):
        raise ValueError("Reference controls need their own v0_controls_<seed> directory")
    active = (E_DPO,) if edpo_only else CONTROL_ARMS
    _verify_control_mirror(output, durable, active)
    originals = verify_originals(root, seed, split_dir, edpo_only=edpo_only)
    source = root / f"v0_{seed}"
    train = source / "frozen_train/train_pairs.jsonl"
    validation = source / "pairs/validation_pairs.jsonl"
    selection = json.loads(train.with_name("selection_manifest.json").read_bytes())
    hashes = {"train_sha256": collection_export_sha256(train, "pairs"),
              "validation_sha256": collection_export_sha256(validation, "pairs")}
    if (prompt_variant(selection["prompt_version"]) != "v0"
            or selection.get("output_sha256") != hashes["train_sha256"]):
        raise ValueError("Saved pairs are not the original frozen v0 selection")
    for method, (manifest, _) in originals["v0"].items():
        if (manifest.get("input_sha256") != hashes["train_sha256"]
                or manifest.get("validation_pairs_sha256") != hashes["validation_sha256"]
                or manifest.get("common_selection") != selection):
            raise ValueError(f"Shared pairs do not match the original v0 {method} manifest")
    load_eval_template(source / "configs/eval_dpo.applied.json", seed, "dpo")
    edpo_plan = {"schema_version": "crsecpo-edpo-v0-v1", "seed": seed, "pairs": hashes,
                 "original_training_manifests": {"dpo": originals["v0"]["dpo"][1]},
                 "original_dpo_evaluation_sha256": sha256(source / "eval/dpo/protocol.json")}
    plan = edpo_plan
    if not edpo_only:
        # Preserve the existing four-arm identity verbatim, including on a later upgrade.
        plan = {"schema_version": "crsecpo-v0-controls-v1", "seed": seed, "pairs": hashes,
                "original_training_manifests": {v: {m: value[1] for m, value in arms.items()}
                                                for v, arms in originals.items()}}
        _bind_plan(output, durable_output, "controls_identity.json", plan, VARIANTS)
    _bind_plan(output, durable_output, "E-DPO_identity.json", edpo_plan, (E_DPO,))
    if cache is not None:
        # Keep the relative references intact without staging old model weights.
        cache = Path(cache).resolve()
        for folder in (f"base_{seed}/pairs", f"v0_{seed}/pairs", f"v0_{seed}/frozen_train"):
            if (root / folder).is_dir():
                staged = cache / folder
                staged.mkdir(parents=True, exist_ok=True)
                subprocess.run(["rsync", "-a", "--", f"{root / folder}/", f"{staged}/"], check=True)
        staged = cache / f"v0_{seed}"
        train = staged / "frozen_train/train_pairs.jsonl"
        validation = staged / "pairs/validation_pairs.jsonl"
        if (collection_export_sha256(train, "pairs") != hashes["train_sha256"]
                or collection_export_sha256(validation, "pairs") != hashes["validation_sha256"]
                or json.loads(train.with_name("selection_manifest.json").read_bytes()) != selection):
            raise ValueError("Cached pair data differs from the verified v0 files")
    for variant in active:
        if variant == E_DPO:
            original, _ = originals["v0"]["dpo"]
        else:
            original, _ = originals[variant]["crsecpo"]
        config = {**original["training_config"], "data_file": str(train), "eval_data_file": str(validation),
                  "validation_candidates_file": str(split_dir / "validation.jsonl"),
                  "output_dir": str(output / "checkpoints" / variant),
                  "reference_control": {"pair_variant": "v0", "variant": variant, **hashes}}
        destination = output / "configs" / f"{variant}.json"
        if not destination.is_file() or json.loads(destination.read_bytes()) != config:
            atomic_write_json(destination, config)
    return plan


def load_eval_template(path, seed, method="crsecpo"):
    """Read the original v0 applied config only if it matches its publication."""
    from .heldout_config import read_applied_evaluation

    path = Path(path)
    if method not in {"dpo", "crsecpo"} or path.name != f"eval_{method}.applied.json":
        raise ValueError(f"Expected the published v0 {method} applied config, got {path}")
    config, _ = read_applied_evaluation(path, path.parent.parent / "eval" / method, method, seed)
    return config


@watch("verifying the original sweep for v0-pair controls")
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    parser.add_argument("seed", type=int)
    parser.add_argument("split_dir")
    parser.add_argument("output")
    parser.add_argument("--durable-output")
    parser.add_argument("--cache")
    parser.add_argument("--e-dpo-only", action="store_true")
    args = parser.parse_args(argv)
    try:
        make_plan(args.root, args.seed, args.split_dir, args.output,
                  durable_output=args.durable_output, cache=args.cache, edpo_only=args.e_dpo_only)
    except (OSError, ValueError, TypeError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Cannot run v0 reference controls: {error}\n")


if __name__ == "__main__":
    main()
