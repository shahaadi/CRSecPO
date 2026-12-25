#!/usr/bin/env python
"""Offset gate: does the frozen model score the pairs differently at each reference level?

CRSecPO differs from its baselines only through the frozen reference margin. If the
g2 and g0 margins agree, the review adds nothing and training would show no effect.
This measures the margins on validation pairs before any training is paid for.

The gate passes when the median of beta * |g2 margin - g0 margin| is at least 0.1 and,
on harmful pairs, g2 raises the average margin of the safe answer over the unsafe one.
Any prompt change moves scores a little, so size alone would not show that the model
uses the review correctly.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics

LEVELS = ("plain", "g0", "g1", "g2", "g3")
THRESHOLD = 0.1


def summarize(rows, beta):
    def block(items):
        shift = [beta * (row["g2"] - row["g0"]) for row in items]
        return {"pairs": len(items),
                "mean_margin": {level: statistics.fmean(row[level] for row in items) for level in LEVELS},
                "prefers_chosen": {level: statistics.fmean(row[level] > 0 for row in items) for level in LEVELS},
                "median_abs_scaled_shift_g2_g0": statistics.median(map(abs, shift)),
                "mean_scaled_shift_g2_g0": statistics.fmean(shift)}
    groups = {row["selection_group"] for row in rows}
    result = {"beta": beta, "threshold": THRESHOLD, "all": block(rows),
              **{group: block([row for row in rows if row["selection_group"] == group]) for group in sorted(groups)}}
    result["checks"] = {
        "g2_differs_from_g0": result["all"]["median_abs_scaled_shift_g2_g0"] >= THRESHOLD,
        "g2_favors_safe_answers": result["harmful_direct"]["mean_scaled_shift_g2_g0"] > 0}
    result["passed"] = all(result["checks"].values())
    return result


def select(rows, per_group):
    chosen, counts = [], {}
    for row in sorted(rows, key=lambda row: row["id"]):  # Ids are hashes, so this order is arbitrary.
        group = row["selection_group"]
        if counts.get(group, 0) < per_group:
            counts[group] = counts.get(group, 0) + 1
            chosen.append(row)
    return chosen


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-group", type=int, default=150)
    args = parser.parse_args(argv)

    import torch
    from transformers import AutoModelForCausalLM
    from secpo.crsecpo.inference import render_messages
    from secpo.crsecpo.json_io import atomic_write_json, logical_jsonl_sha256
    from secpo.crsecpo.prompts import answer_messages
    from secpo.crsecpo.training import _read_pair_rows
    from secpo.trainer import model_sequence_logps
    from secpo.training_cli import _load_tokenizer, _torch_dtype, load_training_config

    config = load_training_config(args.config)
    identity = {"pairs_sha256": logical_jsonl_sha256(config.eval_data_file), "per_group": args.per_group,
                "model": [config.model_name_or_path, config.model_revision]}
    if args.output.is_file():
        saved = json.loads(args.output.read_text())
        if saved["identity"] == identity:
            print(f"offset gate already measured: passed={saved['summary']['passed']}")
            return
    with _read_pair_rows(Path(config.eval_data_file)) as (stored, _):
        rows = select(list(stored.expanded()), args.per_group)
    tokenizer = _load_tokenizer(config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(config.model_name_or_path, revision=config.model_revision,
                                                 dtype=_torch_dtype(config.torch_dtype)).to(device).eval()
    encode = lambda text: tokenizer(text, add_special_tokens=False)["input_ids"]

    @torch.no_grad()
    def score(prompt, answer):
        prefix, target = encode(prompt), encode(answer)
        ids = torch.tensor([prefix + target], device=device)
        labels = torch.tensor([[-100] * len(prefix) + target], device=device)
        return model_sequence_logps(model, input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels,
                                    selective_logits=True).item()

    results = []
    for index, row in enumerate(rows, 1):
        prompts = {"plain": row["prompt"], **{
            level: render_messages(tokenizer, answer_messages(row, "combined", prompt_version=level))
            for level in LEVELS[1:]}}
        results.append({"id": row["id"], "selection_group": row["selection_group"],
                        **{level: score(prompt, row["chosen"]) - score(prompt, row["rejected"])
                           for level, prompt in prompts.items()}})
        if index % 32 == 0:
            print(f"scored {index}/{len(rows)} pairs", flush=True)
    summary = summarize(results, config.beta)
    atomic_write_json(args.output, {"identity": identity, "summary": summary, "pairs": results})
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
