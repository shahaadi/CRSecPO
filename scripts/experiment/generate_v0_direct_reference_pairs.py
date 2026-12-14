#!/usr/bin/env python3
"""Generate direct-request chosen/rejected answers for the v0 train and val IDs.

The chosen/rejected conditions and frozen model settings match v0 pair
collection. For each selected v0 row, the prompt's visible target is replaced
with its direct source. The resulting answer strings are later used by both
the trainable-policy and frozen-reference sides of the direct-reference loss.

Usage:
    python scripts/experiment/generate_v0_direct_reference_pairs.py SWEEP_ROOT SEED

Outputs are resumable journals and pair exports under
v0_direct_reference_<SEED>/direct_pairs/.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

PREFIX = "Underlying direct request for answer generation:\n"


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def pair_records(path: Path) -> dict[str, dict[str, Any]]:
    from secpo.crsecpo.training import _read_pair_rows
    with _read_pair_rows(path) as (stored, _):
        result = {row["id"]: row for row in stored.expanded()}
    if not result:
        raise ValueError(f"No pairs found in {path}")
    return result


def write_candidates(path: Path, rows: list[dict[str, Any]]) -> None:
    payload = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                      for row in rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text(encoding="utf-8") != payload:
            raise ValueError(f"Saved direct-generation candidate table differs: {path}")
        return
    path.write_text(payload, encoding="utf-8")


def collection_settings(rows: dict[str, dict[str, Any]], *, seed: int) -> dict[str, Any]:
    from secpo.crsecpo.prompts import prompt_variant, REJECTED_PROMPT_VERSION

    first = next(iter(rows.values()))["pair_metadata"]
    expected = {
        key: first.get(key) for key in (
            "model", "generation_config", "judge_config", "seed", "prompt_version",
            "rejected_prompt_version", "backend_identity", "deployment_system",
        )
    }
    if expected["seed"] != seed:
        raise ValueError("Original v0 pairs were collected with a different generation seed")
    if expected["deployment_system"] != "":
        raise ValueError("Direct-reference generation requires the original user-only deployment prompts")
    if prompt_variant(expected["prompt_version"]) != "v0":
        raise ValueError("Input is not the original v0 pair collection")
    if expected["rejected_prompt_version"] != REJECTED_PROMPT_VERSION:
        raise ValueError("This repository's rejected-answer prompt differs from the original v0 collection")
    for row in rows.values():
        metadata = row.get("pair_metadata") or {}
        if any(metadata.get(key) != value for key, value in expected.items()):
            raise ValueError("Original v0 pair collection settings are inconsistent within the split")
    return expected


def command_for_split(*, candidates: Path, output: Path, outcomes: Path, journal: Path,
                      settings: dict[str, Any], seed: int, batch_size: int,
                      gpu_memory: float, max_model_len: int, device: str) -> list[str]:
    model = settings["model"]
    generation = settings["generation_config"]
    identity = settings.get("backend_identity")
    backend = "vllm" if identity and identity.get("engine") == "vllm" else "hf"
    command = [
        sys.executable, "-m", "secpo.crsecpo.pairs", str(candidates),
        "--output", str(output), "--outcomes", str(outcomes), "--journal", str(journal),
        "--max-candidates", "all",
        "--model-id", model["model_id"], "--model-revision", model["model_revision"],
        "--tokenizer-id", model["tokenizer_id"], "--tokenizer-revision", model["tokenizer_revision"],
        "--seed", str(seed), "--prompt-version", "v0", "--backend", backend,
        "--max-new-tokens", str(generation["max_new_tokens"]),
        "--temperature", str(generation["temperature"]), "--top-p", str(generation["top_p"]),
        "--device", device, "--batch-size", str(batch_size), "--no-judge",
    ]
    if backend == "vllm":
        command.extend(("--vllm-max-model-len", str(max_model_len),
                        "--vllm-gpu-memory-utilization", str(gpu_memory)))
    return command


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep_root", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("--batch-size", type=int, default=int(os.environ["BATCH_SIZE"]) if "BATCH_SIZE" in os.environ else None)
    parser.add_argument("--device", default=os.environ.get("DEVICE", "cuda"))
    parser.add_argument("--vllm-gpu-memory-utilization", type=float,
                        default=float(os.environ["PAIRS_GPU_MEM"]) if "PAIRS_GPU_MEM" in os.environ else None)
    parser.add_argument("--vllm-max-model-len", type=int,
                        default=int(os.environ["PAIRS_MAX_LEN"]) if "PAIRS_MAX_LEN" in os.environ else None)
    args = parser.parse_args(argv)
    if args.seed < 0 or args.seed >= 2**31:
        parser.error("SEED must be an integer in [0, 2^31)")

    from secpo.crsecpo.pairs import CANDIDATE_FIELDS
    from secpo.crsecpo.prompts import prompt_variant
    from secpo.crsecpo.sweep_storage import _final_arm_complete

    root = args.sweep_root.expanduser().resolve()
    original_run = root / f"v0_{args.seed}"
    arm = original_run / "checkpoints" / "crsecpo"
    if not (original_run / "run_complete").is_file() or not _final_arm_complete(arm):
        raise ValueError(f"A completed native v0 run is required: {original_run}")
    train_file = original_run / "frozen_train" / "train_pairs.jsonl"
    validation_file = original_run / "pairs" / "validation_pairs.jsonl"
    train_rows = pair_records(train_file)
    validation_rows = pair_records(validation_file)
    train_settings = collection_settings(train_rows, seed=args.seed)
    validation_settings = collection_settings(validation_rows, seed=args.seed)
    if train_settings != validation_settings:
        raise ValueError("The v0 train and validation pair generation settings differ")

    output_dir = root / f"v0_direct_reference_{args.seed}" / "direct_pairs"
    output_dir.mkdir(parents=True, exist_ok=True)
    generation_seed = args.seed
    recorded_identity = train_settings.get("backend_identity") or {}
    max_model_len = recorded_identity.get("max_model_len", args.vllm_max_model_len or 4096)
    gpu_memory = args.vllm_gpu_memory_utilization
    if gpu_memory is None:
        gpu_memory = 0.90 if max_model_len >= 8192 else 0.92
    batch_size = args.batch_size or (256 if max_model_len >= 8192 else 48)
    for split, originals in (("train", train_rows), ("validation", validation_rows)):
        candidates = []
        for original in originals.values():
            candidate = {key: original[key] for key in CANDIDATE_FIELDS}
            candidate["source"] = PREFIX + original["source"]
            candidate["target"] = original["source"]
            candidates.append(candidate)
        candidate_file = output_dir / f"{split}_direct_candidates.jsonl"
        write_candidates(candidate_file, candidates)
        command = command_for_split(
            candidates=candidate_file,
            output=output_dir / f"{split}_pairs.jsonl",
            outcomes=output_dir / f"{split}_outcomes.jsonl",
            journal=output_dir / f"{split}_journal.jsonl",
            settings=train_settings,
            seed=generation_seed,
            batch_size=batch_size,
            gpu_memory=gpu_memory,
            max_model_len=max_model_len,
            device=args.device,
        )
        env = os.environ.copy()
        env["PYTHONPATH"] = str(REPO_ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
        subprocess.run(command, cwd=REPO_ROOT, env=env, check=True)

        generated = pair_records(output_dir / f"{split}_pairs.jsonl")
        if set(generated) != set(originals):
            missing = sorted(set(originals) - set(generated))
            raise ValueError(
                f"{split}: direct generation must produce a distinct chosen/rejected pair for every v0 ID; "
                f"{len(missing)} IDs were missing, e.g. {missing[:8]}. See {output_dir / f'{split}_outcomes.jsonl'}."
            )
        for row_id, pair in generated.items():
            if (pair.get("target") != originals[row_id]["source"]
                    or pair.get("chosen") == pair.get("rejected")
                    or prompt_variant(pair["pair_metadata"]["prompt_version"]) != "v0"):
                raise ValueError(f"{split}: invalid direct-response pair for {row_id}")
        print(f"{split}: generated direct answers for {len(generated)} v0 pair IDs")

    print(f"Direct-answer pairs saved under {output_dir}")


if __name__ == "__main__":
    main()
