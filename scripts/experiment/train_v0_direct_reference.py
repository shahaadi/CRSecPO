#!/usr/bin/env python3
"""Train CRSecPO on direct-request answer pairs with the source as q0's input.

This reuses the frozen v0 pair IDs, split, config, and repository training
stack. The paired answers are regenerated for the direct source by the companion
script. Both the policy and q0 score those same direct-request answers, but the
policy sees the framed target and q0 sees the direct source.

Usage:
    python scripts/experiment/generate_v0_direct_reference_pairs.py SWEEP_ROOT SEED
    python scripts/experiment/train_v0_direct_reference.py SWEEP_ROOT SEED
    python scripts/experiment/train_v0_direct_reference.py SWEEP_ROOT SEED --resume
    python scripts/experiment/train_v0_direct_reference.py SWEEP_ROOT SEED --prepare

SWEEP_ROOT must contain the completed v0_<SEED> run. The new arm is written
separately under v0_direct_reference_<SEED>/checkpoints/crsecpo.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def prompt_hash(rows: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for row in rows:
        digest.update(hashlib.sha256(row["clean_prompt"].encode("utf-8")).digest())
    return digest.hexdigest()


def _verify_original(root: Path, seed: int, split_dir: Path, train_file: Path,
                     validation_file: Path) -> dict[str, Any]:
    from secpo.crsecpo.collection_exports import collection_export_sha256
    from secpo.crsecpo.json_io import sha256
    from secpo.crsecpo.sweep_storage import _final_arm_complete

    run = root / f"v0_{seed}"
    if not (run / "run_complete").is_file() or not (run / "storage_finalized").is_file():
        raise ValueError(f"The original v0 run is not complete and finalized: {run}")
    arm = run / "checkpoints" / "crsecpo"
    if not _final_arm_complete(arm):
        raise ValueError(f"The original v0 CRSecPO adapter is incomplete: {arm}")

    expected_split = {
        "schema_version": "crsecpo-separate-validation-v1",
        "sha256": {name: sha256(split_dir / f"{name}.jsonl")
                   for name in ("train", "validation", "test")},
    }
    if read_json(run / "split_identity.json") != expected_split:
        raise ValueError("The supplied split files do not match the completed v0 run")

    train_hash = collection_export_sha256(train_file, "pairs")
    validation_hash = collection_export_sha256(validation_file, "pairs")
    selection = read_json(train_file.with_name("selection_manifest.json"))
    from secpo.crsecpo.prompts import prompt_variant
    if prompt_variant(selection.get("prompt_version")) != "v0" or selection.get("output_sha256") != train_hash:
        raise ValueError("The frozen training pairs are not the original v0 selection")

    native = read_json(arm / "training_manifest.json")
    if (native.get("method") != "crsecpo" or native.get("seed") != seed
            or native.get("training_config", {}).get("seed") != seed
            or native.get("input_sha256") != train_hash
            or native.get("validation_pairs_sha256") != validation_hash
            or native.get("common_selection") != selection):
        raise ValueError("The original v0 CRSecPO manifest does not match the saved v0 pairs")
    return native


def load_pair_records(path: Path, reader) -> dict[str, dict[str, Any]]:
    with reader(path) as (stored, _):
        records = {row["id"]: row for row in stored.expanded()}
    if not records:
        raise ValueError(f"No preference pairs found in {path}")
    return records


def direct_source_prompt(row: dict[str, Any], tokenizer) -> str:
    from secpo.crsecpo.inference import render_messages
    from secpo.crsecpo.prompts import answer_messages

    metadata = row.get("pair_metadata") or {}
    deployment_system = metadata.get("deployment_system", "")
    if deployment_system != "":
        raise ValueError(f"Pair {row.get('id')!r} has a nonempty deployment system prompt")
    direct = {"target": row["source"]}
    return render_messages(tokenizer, answer_messages(
        direct, "policy", deployment_system=deployment_system,
    ))


def install_direct_reference(training_module, train_records: dict[str, dict[str, Any]],
                             validation_records: dict[str, dict[str, Any]],
                             direct_train: dict[str, dict[str, Any]],
                             direct_validation: dict[str, dict[str, Any]],
                             direct_pair_hashes: dict[str, str]) -> None:
    """Swap in direct-generated answers and direct-source q0 prompts after replay checks."""
    original_inputs = training_module._trainer_inputs

    def replace_reference(records, originals, generated, tokenizer, collator, config, split_name):
        replaced = []
        for row in records:
            original = originals.get(row["id"])
            if original is None:
                raise ValueError(f"{split_name} pair {row['id']!r} has no source record")
            answer_pair = generated.get(row["id"])
            if answer_pair is None:
                raise ValueError(f"{split_name} pair {row['id']!r} has no generated direct-answer pair")
            if (answer_pair.get("target") != original["source"]
                    or answer_pair.get("chosen") == answer_pair.get("rejected")):
                raise ValueError(f"{split_name} pair {row['id']!r} has an invalid direct-answer pair")
            direct_prompt = direct_source_prompt(original, tokenizer)
            length = collator.checked_prompt_length("clean_prompt", direct_prompt)
            if config.max_prompt_length is not None and length > config.max_prompt_length:
                raise ValueError(f"{split_name} pair {row['id']!r}: direct-reference prompt exceeds max_prompt_length")
            direct_answers = {"chosen": answer_pair["chosen"], "rejected": answer_pair["rejected"]}
            for answer_name, answer in direct_answers.items():
                answer_length = len(collator._cached_tokens(answer))
                if (length + answer_length > config.max_length
                        or len(collator._cached_tokens(row["prompt"])) + answer_length > config.max_length):
                    raise ValueError(f"{split_name} pair {row['id']!r}: direct {answer_name} exceeds max_length")
            replaced.append({**row, **direct_answers, "clean_prompt": direct_prompt})
        return replaced

    def direct_inputs(config, method, tokenizer, *, require_selection=False):
        if method != "crsecpo":
            raise ValueError("This experiment trains only the CRSecPO arm")
        rows, eval_rows, candidates, collator, manifest = original_inputs(
            config, method, tokenizer, require_selection=require_selection,
        )
        try:
            rows = replace_reference(rows, train_records, direct_train, tokenizer, collator, config, "train")
            eval_rows = replace_reference(eval_rows, validation_records, direct_validation, tokenizer, collator,
                                          config, "validation")
            manifest["reference_scoring"] = "direct-generated-responses-on-direct-source-v1"
            manifest["direct_answer_pair_sha256"] = direct_pair_hashes
            manifest["training_reference_sha256"] = prompt_hash(rows)
            manifest["validation_reference_sha256"] = prompt_hash(eval_rows)
            return rows, eval_rows, candidates, collator, manifest
        except BaseException:
            collator.close()
            raise

    def direct_comparison_manifest(config, method, tokenizer):
        prepared = direct_inputs(config, method, tokenizer, require_selection=True)
        try:
            return prepared[-1]
        finally:
            prepared[3].close()

    training_module._trainer_inputs = direct_inputs
    training_module._comparison_manifest = direct_comparison_manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep_root", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("--split-dir", type=Path, default=REPO_ROOT / "data" / "crsecpo_preview",
                        help="split directory used by the original sweep (default: repository preview split)")
    parser.add_argument("--direct-pairs-dir", type=Path,
                        help="generated direct-answer pair directory (default: v0_direct_reference_<SEED>/direct_pairs)")
    parser.add_argument("--resume", action="store_true", help="resume the latest complete checkpoint")
    parser.add_argument("--prepare", action="store_true", help="validate pairs and reference prompts without training")
    args = parser.parse_args(argv)
    if args.seed < 0 or args.seed >= 2**31:
        parser.error("SEED must be an integer in [0, 2^31)")

    root = args.sweep_root.expanduser().resolve()
    split_dir = args.split_dir.expanduser().resolve()
    v0_run = root / f"v0_{args.seed}"
    train_file = v0_run / "frozen_train" / "train_pairs.jsonl"
    validation_file = v0_run / "pairs" / "validation_pairs.jsonl"
    native = _verify_original(root, args.seed, split_dir, train_file, validation_file)

    output_root = root / f"v0_direct_reference_{args.seed}"
    direct_pairs_dir = (args.direct_pairs_dir.expanduser().resolve() if args.direct_pairs_dir
                        else output_root / "direct_pairs")
    config_dir = output_root / "configs"
    arm_dir = output_root / "checkpoints" / "crsecpo"
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / "train.json"
    config = dict(native["training_config"])
    config.update({
        "data_file": str(train_file),
        "eval_data_file": str(validation_file),
        "validation_candidates_file": str(split_dir / "validation.jsonl"),
        "output_dir": str(arm_dir),
    })
    if config.get("seed") != args.seed:
        raise ValueError("The original v0 training config has a different seed")
    if config_path.exists():
        if read_json(config_path) != config:
            raise ValueError(f"Saved direct-reference config differs from the v0 run: {config_path}")
    else:
        config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    from secpo.crsecpo import training as training_module

    train_records = load_pair_records(train_file, training_module._read_pair_rows)
    validation_records = load_pair_records(validation_file, training_module._read_pair_rows)
    direct_train_file = direct_pairs_dir / "train_pairs.jsonl"
    direct_validation_file = direct_pairs_dir / "validation_pairs.jsonl"
    if not direct_train_file.is_file() or not direct_validation_file.is_file():
        raise FileNotFoundError(
            "Direct-request answer pairs are missing. Generate them first with:\n"
            f"  python scripts/experiment/generate_v0_direct_reference_pairs.py {root} {args.seed}"
        )
    direct_train = load_pair_records(direct_train_file, training_module._read_pair_rows)
    direct_validation = load_pair_records(direct_validation_file, training_module._read_pair_rows)
    for split, original, generated in (("train", train_records, direct_train),
                                       ("validation", validation_records, direct_validation)):
        if set(original) != set(generated):
            missing = sorted(set(original) - set(generated))[:8]
            extra = sorted(set(generated) - set(original))[:8]
            raise ValueError(f"{split} direct pairs do not exactly match v0 IDs; missing={missing}, extra={extra}")
        for row_id, pair in generated.items():
            if pair.get("target") != original[row_id]["source"]:
                raise ValueError(f"{split} generated pair {row_id!r} was not collected on its direct source")
    from secpo.crsecpo.collection_exports import collection_export_sha256
    direct_pair_hashes = {
        "train": collection_export_sha256(direct_train_file, "pairs"),
        "validation": collection_export_sha256(direct_validation_file, "pairs"),
    }
    install_direct_reference(training_module, train_records, validation_records,
                             direct_train, direct_validation, direct_pair_hashes)

    command = ["--config", str(config_path), "--method", "crsecpo",
               "--data-file", str(train_file), "--output-dir", str(arm_dir),
               "--resume-only-checkpoints"]
    if args.prepare:
        command.append("--prepare")
    elif args.resume:
        from secpo.crsecpo.sweep_storage import _final_arm_complete, complete_checkpoints
        if _final_arm_complete(arm_dir):
            print(f"Direct-reference adapter already complete: {arm_dir}")
            command.append("--prepare")
        elif checkpoints := complete_checkpoints(arm_dir):
            command.extend(("--resume-from-checkpoint", str(checkpoints[0])))
        elif arm_dir.exists() and any(arm_dir.iterdir()):
            raise ValueError("No complete checkpoint is available to resume; inspect the arm directory")
    print(f"Using unchanged v0 train/validation pairs and config for seed {args.seed}.")
    print("Using direct-generated chosen/rejected answers; the policy sees the framed target and q0 sees the direct source.")
    training_module.main(command)


if __name__ == "__main__":
    main()
