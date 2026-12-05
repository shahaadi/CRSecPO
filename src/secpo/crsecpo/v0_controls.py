"""Verify a completed legacy sweep and plan four reference-only v0-pair controls."""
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
METHODS = ("sft", "dpo", "crsecpo")


def verify_originals(root, seed, split_dir):
    from .sweep_storage import _final_arm_complete, _verified_final_steps

    root, split_dir = Path(root), Path(split_dir)
    base = root / f"base_{seed}"
    if not (base / "sweep_complete").is_file():
        raise ValueError(f"Original sweep {seed} is not complete")
    splits = {split: sha256(split_dir / f"{split}.jsonl") for split in ("train", "validation", "test")}
    manifests = {}
    for name in ("base", "v0", "v1", "v2", "v3", "v4"):
        run = root / f"{name}_{seed}"
        report(run, "verifying saved training and evaluation for v0-pair controls")
        if not all((run / marker).is_file() for marker in ("run_complete", "storage_finalized")):
            raise ValueError(f"Missing original completion or archival receipt: {run}")
        if json.loads((run / "split_identity.json").read_bytes()) != {
                "schema_version": "crsecpo-separate-validation-v1", "sha256": splits}:
            raise ValueError(f"Candidate split hashes differ from the original run: {run}")
        if name == "base":
            if not (run / "eval/base/protocol.json").is_file():
                raise ValueError(f"Missing original base evaluation: {run}")
            continue
        _verified_final_steps(run)
        manifests[name] = {}
        for method in METHODS:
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


def make_plan(root, seed, split_dir, output, *, durable_output=None, cache=None):
    """Expose only the v0 corpus and write configs/identity only under the new run."""
    root, split_dir, output = map(lambda path: Path(path).resolve(), (root, split_dir, output))
    if output.name != f"v0_controls_{seed}" or any(
            root / f"{name}_{seed}" in (output, *output.parents)
            for name in ("base", "v0", "v1", "v2", "v3", "v4")):
        raise ValueError("Reference controls need their own v0_controls_<seed> directory")
    originals = verify_originals(root, seed, split_dir)
    source = root / f"v0_{seed}"
    train = source / "frozen_train/train_pairs.jsonl"
    validation = source / "pairs/validation_pairs.jsonl"
    selection = json.loads(train.with_name("selection_manifest.json").read_bytes())
    hashes = {"train_sha256": collection_export_sha256(train, "pairs"),
              "validation_sha256": collection_export_sha256(validation, "pairs")}
    if (prompt_variant(selection["prompt_version"]) != "v0"
            or selection.get("output_sha256") != hashes["train_sha256"]):
        raise ValueError("Saved pairs are not the original frozen v0 selection")
    for method in METHODS:
        manifest, _ = originals["v0"][method]
        if (manifest.get("input_sha256") != hashes["train_sha256"]
                or manifest.get("validation_pairs_sha256") != hashes["validation_sha256"]
                or manifest.get("common_selection") != selection):
            raise ValueError(f"Shared pairs do not match the original v0 {method} manifest")
    plan = {"schema_version": "crsecpo-v0-controls-v1", "seed": seed, "pairs": hashes,
            "original_training_manifests": {v: {m: value[1] for m, value in arms.items()}
                                            for v, arms in originals.items()}}
    binding = output / "controls_identity.json"
    if (durable_output and (remote := Path(durable_output) / binding.name) != binding
            and remote.is_file() and json.loads(remote.read_bytes()) != plan):
        raise ValueError("Drive control outputs are bound to a different original sweep")
    if binding.is_file():
        if json.loads(binding.read_bytes()) != plan:
            raise ValueError("Saved reference controls are bound to a different original sweep")
    else:
        if (output / "checkpoints").is_dir() and any((output / "checkpoints").iterdir()):
            raise ValueError("Existing control checkpoints have no input binding")
        atomic_write_json(binding, plan)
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
    for variant in VARIANTS:
        original, _ = originals[variant]["crsecpo"]
        config = {**original["training_config"], "data_file": str(train), "eval_data_file": str(validation),
                  "validation_candidates_file": str(split_dir / "validation.jsonl"),
                  "output_dir": str(output / "checkpoints" / variant),
                  "reference_control": {"pair_variant": "v0", "variant": variant, **hashes}}
        destination = output / "configs" / f"{variant}.json"
        if not destination.is_file() or json.loads(destination.read_bytes()) != config:
            atomic_write_json(destination, config)
    return plan


def load_eval_template(path, seed):
    """Read the original v0 applied config only if it matches its publication."""
    from .evaluation import _hash, _judge_template_sha256, _verify_protocol
    from .inference import GenerationConfig
    from .prompts import RUBRIC

    path = Path(path)
    config = json.loads(path.read_bytes())
    protocol = _verify_protocol(path.parent.parent / "eval/crsecpo")
    if (config["seed"] != seed or protocol["seed"] != seed
            or config["model"] != protocol["checkpoints"]["crsecpo"]["model"]
            or config["judge_model"] != protocol["judge"]["model"]
            or GenerationConfig(**config["generation"]).to_dict() != protocol["generation_config"]
            or GenerationConfig(**config["judge_generation"]).to_dict() != protocol["judge_config"]
            or _hash(config.get("rubric", RUBRIC)) != protocol["rubric_sha256"]
            or _judge_template_sha256() != protocol["judge_template_sha256"]
            or ("judge_max_completion_tokens" in protocol
                and config.get("judge_max_completion_tokens") != protocol["judge_max_completion_tokens"])):
        raise ValueError("The original v0 applied evaluation config does not match its published protocol")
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
    args = parser.parse_args(argv)
    try:
        make_plan(args.root, args.seed, args.split_dir, args.output,
                  durable_output=args.durable_output, cache=args.cache)
    except (OSError, ValueError, TypeError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Cannot run v0 reference controls: {error}\n")


if __name__ == "__main__":
    main()
