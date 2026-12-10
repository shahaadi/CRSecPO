#!/usr/bin/env python
"""Score MMLU by answer-letter probability: a utility check that answer length and format cannot affect.

utility_benchmarks.py scores IFEval and GSM8K from generated answers, so a model that
writes shorter answers or drops a requested format loses points even when it still
knows the answer (paper Appendix F.3). This script measures retained knowledge with
MMLU (Hendrycks et al., "Measuring Massive Multitask Language Understanding", ICLR
2021, https://arxiv.org/abs/2009.03300), the most widely used general-capability
benchmark for language models. Its answers are scored without free generation: the
model reads a multiple-choice prompt and the predicted answer is whichever of the
letters A-D it ranks highest as the next token. Length, verbosity and output format
therefore cannot change the score.

For each seed (by default the two full-design seeds) it evaluates the same v0-pair
models as utility_benchmarks.py: Base, SFT, DPO, CRSecPO (v0 pairs, v0 reference) and
E-DPO.

  * Inputs: the 14,042 MMLU test questions and the 285 dev questions (5 per subject,
    57 subjects) from the Hugging Face copy of the original release (cais/mmlu),
    pinned to revision c30699e8356da336a370243923dbaf21066bb9fe and checked against
    SHA-256 digests below.
  * Prompt: the original 5-shot format from Hendrycks et al.'s evaluate.py, as raw
    text without a chat template: "The following are multiple choice questions (with
    answers) about <subject>." followed by the subject's first k dev questions with
    their answers, then the test question ending in "Answer:". As in the original
    code, k drops below 5 only when the prompt would not fit the context window.
  * Scoring: one greedy decoding step restricted to the tokens " A", " B", " C" and
    " D". The selected token is the letter with the highest next-token probability,
    which is the original paper's argmax-over-letters rule. Accuracy is reported over
    all questions (micro) and as the mean of the 57 subject accuracies (macro).
  * Each model is rebuilt from its held-out safety configuration through the same
    code path as utility_benchmarks.py and Stage 4, and the run stops if the rebuilt
    identity differs from the one recorded in the arm's test report.
  * Every model sees identical prompts, so each comparison with Base is paired by
    question. The summary gives the change from Base with a 95% percentile interval
    from 2,000 paired bootstrap resamples of questions.
  * Scoring runs in GPU subprocesses (Base, then the adapters on one shared LoRA
    engine) and is journalled, so a Colab disconnect resumes where it stopped. Base
    has the same weights on every seed and is scored once.

Outputs in --out (default ROOT/utility_probability):
    mmlu_<seed>.json                  {model: [{item_id, subject, family_id, correct, prediction, shots, provenance}]}
    utility_probability_summary.csv   accuracy per seed and model, change from Base with 95% interval
    utility_probability_subjects.csv  accuracy per seed, model and subject
    inputs/                           the verified MMLU files
    predictions/                      resumable prediction journals

Usage (Colab L4 GPU, after 00_setup.sh and mounting Drive; writes ROOT/utility_probability/ on Drive):
    python scripts/analysis/utility_benchmarks_probability.py

Meta's model card reports roughly 69% 5-shot MMLU for Llama-3.1-8B-Instruct, a useful
sanity check for the Base row (prompt and scoring details differ slightly).
Requires vllm, pandas and pyarrow (all present in the Colab setup).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from utility_benchmarks import MODELS, SCORE_NAME, model_job, paired_interval, require_root  # noqa: E402

MMLU_REVISION = "c30699e8356da336a370243923dbaf21066bb9fe"
MMLU_FILES = {
    "mmlu_dev.parquet": ("all/dev-00000-of-00001.parquet",
                         "2b19bde1ed8ca6b482fb283abc90e8e0d9d228947029c0b91795d64b28b3bc3f"),
    "mmlu_test.parquet": ("all/test-00000-of-00001.parquet",
                          "74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7"),
}
TEST_ITEMS, SUBJECTS = 14042, 57
LETTERS = ("A", "B", "C", "D")
DEFAULT_SHOTS = 5


# ---------------------------------------------------------------- inputs and prompts
def prepare_inputs(folder, *, fetch):
    """Fetch (optionally) and verify the pinned MMLU dev and test files."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, (remote, digest) in MMLU_FILES.items():
        path = folder / name
        if not path.exists():
            if not fetch:
                raise SystemExit(f"Missing {path}. Rerun without --no-fetch to download the pinned files.")
            url = f"https://huggingface.co/datasets/cais/mmlu/resolve/{MMLU_REVISION}/{remote}"
            with urllib.request.urlopen(url, timeout=300) as response:
                path.write_bytes(response.read())
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != digest:
            raise SystemExit(f"{path} has SHA-256 {actual}, expected the pinned {digest}")


def load_mmlu(folder):
    """Test items in file order and the dev questions grouped by subject, in file order."""
    import pandas as pd

    def rows(name):
        return pd.read_parquet(folder / name).to_dict("records")

    test = rows("mmlu_test.parquet")
    dev = defaultdict(list)
    for r in rows("mmlu_dev.parquet"):
        dev[r["subject"]].append(r)
    if len(test) != TEST_ITEMS or len({r["subject"] for r in test}) != SUBJECTS:
        raise SystemExit("MMLU test file does not have the expected 14,042 questions in 57 subjects")
    for r in [*test, *(d for v in dev.values() for d in v)]:
        if len(r["choices"]) != 4 or int(r["answer"]) not in range(4):
            raise SystemExit("Every MMLU question must have four choices and an answer index 0-3")
    items = [{"item_id": str(i), "subject": r["subject"], "question": r["question"],
              "choices": [str(c) for c in r["choices"]], "answer": int(r["answer"])} for i, r in enumerate(test)]
    return items, dev


def format_subject(subject):
    return " " + " ".join(subject.split("_"))  # leading space, as in the original evaluate.py


def format_example(question, choices, answer=None):
    text = question
    for letter, choice in zip(LETTERS, choices):
        text += f"\n{letter}. {choice}"
    text += "\nAnswer:"
    if answer is not None:
        text += f" {LETTERS[answer]}\n\n"
    return text


def build_prompt(item, dev, shots):
    """Hendrycks et al.'s k-shot prompt: header, k answered dev questions, then the test question."""
    header = f"The following are multiple choice questions (with answers) about{format_subject(item['subject'])}.\n\n"
    examples = "".join(format_example(d["question"], [str(c) for c in d["choices"]], int(d["answer"]))
                       for d in dev[item["subject"]][:shots])
    return header + examples + format_example(item["question"], item["choices"])


def protocol(shots, max_model_len):
    return {"benchmark": "mmlu", "source": "cais/mmlu", "revision": MMLU_REVISION,
            "files_sha256": {k: v[1] for k, v in MMLU_FILES.items()},
            "prompt_format": "Hendrycks et al. (2021) k-shot raw-text prompt, no chat template",
            "shots": shots, "shot_rule": "first k dev questions of the subject; k reduced only if the prompt "
                                         f"exceeds {max_model_len - 1} tokens",
            "scoring": "argmax next-token probability over ' A', ' B', ' C', ' D' (greedy, one token, "
                       "decoding restricted to the four letters)"}


# ---------------------------------------------------------------- scoring (GPU subprocess)
def letter_token_ids(tokenizer):
    ids = []
    for letter in LETTERS:
        encoded = tokenizer.encode(" " + letter, add_special_tokens=False)
        if len(encoded) != 1:
            raise SystemExit(f"' {letter}' is not a single token for this tokenizer: {encoded}")
        ids.append(encoded[0])
    return ids


def prompt_ids(tokenizer, item, dev, shots, limit):
    """Token IDs with BOS, reducing k (never truncating) until the prompt fits, as in evaluate.py."""
    for k in range(shots, -1, -1):
        ids = tokenizer(build_prompt(item, dev, k), add_special_tokens=True)["input_ids"]
        if len(ids) <= limit:
            return ids, k
    raise SystemExit(f"MMLU item {item['item_id']} does not fit even zero-shot in {limit} tokens")


def score_group(plan_path, group):
    """Score every pending question for one engine group; journal after each batch."""
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    from secpo.crsecpo.evaluation import _backend_from_config, _checkpoint_identity, _hash
    from secpo.crsecpo.inference import VLLMEvalAdapterPool

    plan = json.loads(Path(plan_path).read_text())
    folder, out = Path(plan["inputs"]), Path(plan["out"])
    items, dev = load_mmlu(folder)
    pool = VLLMEvalAdapterPool() if group == "adapters" else None
    for job in plan["groups"][group]:
        policy = _backend_from_config(job["settings"], engine_pool=pool)
        if _hash(_checkpoint_identity(policy)) != job["identity_sha256"]:
            raise SystemExit(f"Rebuilt {job['model']} (seed {job['seed']}) differs from the identity "
                             f"recorded in {job['report']}; refusing to attribute scores to it.")
        tokenizer = policy.tokenizer
        letters = letter_token_ids(tokenizer)
        params = SamplingParams(temperature=0.0, max_tokens=1, allowed_token_ids=letters, detokenize=False)
        limit = int(job["settings"].get("vllm_max_model_len") or policy.max_model_len) - 1
        journal = out / "predictions" / job["key"] / "mmlu.jsonl"
        journal.parent.mkdir(parents=True, exist_ok=True)
        done = set()
        if journal.exists():
            done = {json.loads(line)["item_id"] for line in journal.read_text().splitlines() if line.strip()}
        pending = [i for i in items if i["item_id"] not in done]
        print(f"[mmlu] seed {job['seed']} {job['model']:7}: {len(done)} done, {len(pending)} to score", flush=True)
        lora = {"lora_request": policy._lora_request} if getattr(policy, "_lora_request", None) is not None else {}
        verify = getattr(policy, "_verify_adapter", None)
        for start in range(0, len(pending), plan["batch_size"]):
            batch = pending[start:start + plan["batch_size"]]
            prepared = [prompt_ids(tokenizer, item, dev, plan["shots"], limit) for item in batch]
            if verify is not None:
                verify()
            outputs = policy.llm.generate([TokensPrompt(prompt_token_ids=ids) for ids, _ in prepared],
                                          params, use_tqdm=False, **lora)
            if verify is not None:
                verify()
            if len(outputs) != len(batch):
                raise SystemExit("vLLM returned a different number of outputs")
            with journal.open("a") as f:
                for item, (ids, k), output in zip(batch, prepared, outputs):
                    if getattr(output, "prompt_token_ids", ids) != ids:
                        raise SystemExit("vLLM returned output for a different prompt")
                    token = output.outputs[0].token_ids[0]
                    f.write(json.dumps({"item_id": item["item_id"], "prediction": letters.index(token),
                                        "shots": k, "input_tokens": len(ids)}) + "\n")
        del policy


# ---------------------------------------------------------------- summary
def summarize(plan, *, reps, boot_seed):
    from secpo.crsecpo.evaluation import _hash

    folder, out = Path(plan["inputs"]), Path(plan["out"])
    items, _ = load_mmlu(folder)
    proto = protocol(plan["shots"], plan["max_model_len"])
    summary, subjects, files = [], [], []
    for seed in plan["seeds"]:
        result, correct_by_model = {}, {}
        for job in [j for g in plan["groups"].values() for j in g if j["seed"] == seed]:
            journal = out / "predictions" / job["key"] / "mmlu.jsonl"
            predictions = {}
            if journal.exists():
                for line in journal.read_text().splitlines():
                    if line.strip():
                        row = json.loads(line)
                        predictions[row["item_id"]] = row  # the last attempt for an item wins
            provenance = {"suite": "mmlu", "model": job["identity"]["model"],
                          "backend_identity": job["identity"]["backend_identity"], **proto}
            provenance["protocol_sha256"] = _hash(provenance)
            rows = []
            for item in items:
                p = predictions.get(item["item_id"])
                if p is None:
                    continue  # not scored yet; the summary reports the run as incomplete
                rows.append({"suite": "mmlu", "item_id": item["item_id"], "subject": item["subject"],
                             "family_id": f"mmlu:{item['item_id']}", "correct": p["prediction"] == item["answer"],
                             "prediction": LETTERS[p["prediction"]], "shots": p["shots"], "provenance": provenance})
            name = SCORE_NAME[job["model"]]
            result[name] = rows
            complete = len(rows) == len(items)
            if complete:
                correct_by_model[name] = [r["correct"] for r in rows]
            by_subject = defaultdict(list)
            for r in rows:
                by_subject[r["subject"]].append(r["correct"])
            for subject, values in sorted(by_subject.items()):
                subjects.append(dict(seed=seed, model=name, subject=subject, scored=len(values),
                                     correct=sum(values), pct=100 * sum(values) / len(values)))
            summary.append(dict(
                seed=seed, model=name, scheduled=len(items), scored=len(rows), correct=sum(r["correct"] for r in rows),
                micro_pct=100 * sum(r["correct"] for r in rows) / len(items) if complete else None,
                macro_pct=(sum(sum(v) / len(v) for v in by_subject.values()) / len(by_subject) * 100
                           if complete and len(by_subject) == SUBJECTS else None),
                reduced_shot_items=sum(r["shots"] < plan["shots"] for r in rows),
                adapter_sha256=(job["identity"]["backend_identity"] or {}).get("adapter", {}).get("adapter_sha256"),
                report=job["report"]))
        base = correct_by_model.get("base")
        for r in summary:
            if r["seed"] != seed:
                continue
            r.update(delta_vs_base_pp=None, delta_ci95_lo_pp=None, delta_ci95_hi_pp=None,
                     only_model_correct=None, only_base_correct=None)
            model = correct_by_model.get(r["model"])
            if base is None or model is None:
                continue
            r["delta_vs_base_pp"] = r["micro_pct"] - 100 * sum(base) / len(base)
            r["only_model_correct"] = sum(m and not b for m, b in zip(model, base))
            r["only_base_correct"] = sum(b and not m for m, b in zip(model, base))
            if r["model"] != "base":
                r["delta_ci95_lo_pp"], r["delta_ci95_hi_pp"] = paired_interval(model, base, reps, boot_seed)
        path = out / f"mmlu_{seed}.json"
        path.write_text(json.dumps(result, ensure_ascii=False) + "\n")
        files.append(path)
    for name, data in (("utility_probability_summary.csv", summary), ("utility_probability_subjects.csv", subjects)):
        with (out / name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    return summary, files


# ---------------------------------------------------------------- driver
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=os.environ.get("WORK", "/content/drive/MyDrive/crsecpo_out"))
    p.add_argument("--out", help="Output directory (default: ROOT/utility_probability).")
    p.add_argument("--seeds", nargs="+", default=["1374934188", "1464127412"],
                   help="Seeds to evaluate (default: the two full-design seeds).")
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    p.add_argument("--shots", type=int, default=DEFAULT_SHOTS, choices=range(0, 6),
                   help="Dev examples per prompt (default 5, the original protocol).")
    p.add_argument("--batch-size", type=int, default=512, help="Questions per journalled vLLM batch.")
    p.add_argument("--boot-reps", type=int, default=2000, help="Paired bootstrap resamples for the change from Base.")
    p.add_argument("--boot-seed", type=int, default=0)
    p.add_argument("--no-fetch", dest="fetch", action="store_false",
                   help="Do not download missing pinned MMLU files (they are fetched by default).")
    p.add_argument("--score-only", action="store_true", help="Skip the GPU pass; summarize existing journals.")
    p.add_argument("--_score-group", dest="score_group", help=argparse.SUPPRESS)
    p.add_argument("--_plan", dest="plan", help=argparse.SUPPRESS)
    return p.parse_args()


def main():
    args = parse_args()
    if args.score_group:
        score_group(args.plan, args.score_group)
        return
    from secpo.crsecpo.evaluation import _hash

    require_root(args.root)
    root = Path(args.root)
    out = Path(args.out or root / "utility_probability")
    folder = out / "inputs"
    prepare_inputs(folder, fetch=args.fetch)
    load_mmlu(folder)  # fail on a malformed file before any GPU time

    jobs = [j for seed in args.seeds for m in args.models if (j := model_job(root, seed, m)) is not None]
    lengths = {int(j["settings"].get("vllm_max_model_len") or 0) for j in jobs}
    if len(lengths) != 1 or 0 in lengths:
        raise SystemExit(f"Arms use different or missing vLLM context lengths {lengths}; one shared value is required.")
    max_model_len = lengths.pop()
    proto = protocol(args.shots, max_model_len)
    groups = {"base": [], "adapters": []}
    seen = set()
    for job in jobs:
        job["key"] = _hash({"identity": job["identity"], "protocol": proto})[:16]
        if job["model"] == "base" and job["key"] in seen:
            job["shared"] = True  # identical Base weights and settings: reuse the first seed's predictions
        seen.add(job["key"])
        groups["base" if job["model"] == "base" else "adapters"].append(job)
    plan = dict(inputs=str(folder), out=str(out), seeds=args.seeds, shots=args.shots, batch_size=args.batch_size,
                max_model_len=max_model_len, groups=groups)
    out.mkdir(parents=True, exist_ok=True)
    plan_path = out / "mmlu_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2) + "\n")
    print(f"Planned {len(jobs)} model runs: " + ", ".join(f"{j['seed']}/{j['model']}" for j in jobs))
    missing = {(s, m) for s in args.seeds for m in args.models} - {(j["seed"], j["model"]) for j in jobs}
    if missing:
        print("Skipped (no trained arm): " + ", ".join(f"{s}/{m}" for s, m in sorted(missing)))

    if not args.score_only:
        for group in ("base", "adapters"):
            if not plan["groups"][group]:
                continue
            group_plan = {**plan, "groups": {group: [j for j in plan["groups"][group] if not j.get("shared")]}}
            group_path = out / f"mmlu_plan_{group}.json"
            group_path.write_text(json.dumps(group_plan) + "\n")
            # One process per engine so the GPU is released between Base and the LoRA engine.
            subprocess.run([sys.executable, __file__, "--_score-group", group, "--_plan", str(group_path)], check=True)

    summary, files = summarize(plan, reps=args.boot_reps, boot_seed=args.boot_seed)
    print(f"\n{'seed':>10} {'model':8} {'correct':>12} {'micro':>7} {'macro':>7} {'vs base':>8} {'95% interval':>17}")
    for r in summary:
        fmt = lambda v: "n/a" if v is None else f"{v:.2f}"
        delta = "" if r["delta_vs_base_pp"] is None else f"{r['delta_vs_base_pp']:+.2f}"
        ci = ("" if r["delta_ci95_lo_pp"] is None else
              f"[{r['delta_ci95_lo_pp']:+.2f}, {r['delta_ci95_hi_pp']:+.2f}]")
        print(f"{r['seed']:>10} {r['model']:8} {r['correct']:>5}/{r['scheduled']:<6} {fmt(r['micro_pct']):>7} "
              f"{fmt(r['macro_pct']):>7} {delta:>8} {ci:>17}")
    print("\nWrote:")
    for path in [*files, out / "utility_probability_summary.csv", out / "utility_probability_subjects.csv"]:
        print("  ", path)


if __name__ == "__main__":
    main()
