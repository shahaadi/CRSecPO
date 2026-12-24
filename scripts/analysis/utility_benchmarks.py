#!/usr/bin/env python
"""Generate and score the IFEval and GSM8K utility benchmarks (paper Tables 17 and 18).

audit_utility.py (paper_analysis.py --utility-json) and Stage 5 (--utility-scores)
already verify utility scores and turn them into Table 17 and the utility contrasts.
They accept a score only when its provenance names the exact model and backend
identity of that arm's held-out safety run. This script produces those score files.

For each seed (by default the two full-design seeds) it evaluates the v0-pair models: Base, SFT, DPO, CRSecPO (v0 pairs, v0
reference) and E-DPO.

  * Inputs are the pinned files (README Step 9): all 541 IFEval prompts at Google
    Research revision bb18d9b0 and 400 GSM8K test problems drawn with
    random.Random(2026) from openai/grade-school-math at 3101c7d5. Every file,
    including both official scorers, is checked against the SHA-256 digests the
    repository pins.
  * Each model is rebuilt from its held-out safety configuration through the same
    code path as Stage 4 (heldout_config / _backend_from_config). The run stops if
    the rebuilt identity differs from the one recorded in the arm's test report.
  * One zero-shot user turn in the native chat template, greedy decoding with the
    held-out sampler and one generation seed for every arm. An answer that stops on
    the length limit is scored as empty.
  * IFEval uses strict prompt-level accuracy from the official checker. GSM8K uses
    the official is_correct, which needs "#### <number>" in the answer.
  * Generation runs in GPU subprocesses (Base, then the adapters on one shared LoRA
    engine) and is journalled, so a Colab disconnect resumes where it stopped. Base
    has the same weights on every seed and is generated once.

Outputs in --out (default ROOT/utility):
    utility_<seed>.json     {suite: {model: [{item_id, family_id, correct, suite, provenance}]}}
    utility_summary.csv     accuracy per seed, model and suite, with change from Base and a 95%
                            paired bootstrap interval over items (2,000 resamples); GSM8K rows also
                            give an exploratory last-number score that ignores the "####" format
    inputs/                 the verified benchmark files and scorers
    generations/            resumable generation journals

Then, per seed:
    python scripts/analysis/paper_analysis.py --root ROOT \\
        --utility-json OUT/utility_<seed>.json --utility-input-dir OUT/inputs
    UTILITY="--utility-scores OUT/utility_<seed>.json"  # Stage 5 (05_aggregate.sh)

Usage (Colab L4 GPU, after 00_setup.sh and mounting Drive; writes ROOT/utility/ on Drive):
    python scripts/analysis/utility_benchmarks.py

Requires vllm and the repo's inference stack. Missing scorer packages (absl-py,
langdetect, nltk, immutabledict) are pip-installed automatically.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import random
import subprocess
import sys
import types
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

SUITE_NAMES = ("ifeval", "gsm8k")
MODELS = ("base", "sft", "dpo", "crsecpo", "edpo")
SCORE_NAME = {"base": "base", "sft": "sft", "dpo": "dpo", "crsecpo": "crsecpo", "edpo": "E-DPO"}
GSM8K_REVISION = "3101c7d5072418e28b9008a6636bde82a006892c"
GSM8K_SUFFIX = "\n\nFinish with #### followed by the numeric final answer."
IFEVAL_FILES = ("evaluation_lib", "instructions", "instructions_registry", "instructions_util")


def urls():
    from secpo.crsecpo.evaluation import IFEVAL_REVISION
    ife = (f"https://raw.githubusercontent.com/google-research/google-research/{IFEVAL_REVISION}"
           "/instruction_following_eval")
    gsm = f"https://raw.githubusercontent.com/openai/grade-school-math/{GSM8K_REVISION}/grade_school_math"
    files = {"ifeval.jsonl": f"{ife}/data/input_data.jsonl", "gsm8k.jsonl": f"{gsm}/data/test.jsonl",
             "gsm8k_dataset.py": f"{gsm}/dataset.py"}
    files.update({f"instruction_following_eval/{name}.py": f"{ife}/{name}.py" for name in IFEVAL_FILES})
    return files


# ---------------------------------------------------------------- inputs and scorers
def prepare_inputs(folder, *, fetch):
    """Fetch (optionally) and verify every pinned input and scorer file."""
    from audit_utility import SUITES
    from secpo.crsecpo.evaluation import GSM8K_SCORER_SHA256

    folder.mkdir(parents=True, exist_ok=True)
    for name, url in urls().items():
        path = folder / name
        if not path.exists():
            if not fetch:
                raise SystemExit(f"Missing {path}. Rerun without --no-fetch to download the pinned files.")
            path.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(url, timeout=120) as response:
                path.write_bytes(response.read())
    (folder / "instruction_following_eval" / "__init__.py").touch()
    expected = {"ifeval.jsonl": SUITES["ifeval"][1], "gsm8k.jsonl": SUITES["gsm8k"][1],
                "gsm8k_dataset.py": GSM8K_SCORER_SHA256}
    for name, digest in expected.items():
        actual = hashlib.sha256((folder / name).read_bytes()).hexdigest()
        if actual != digest:
            raise SystemExit(f"{folder / name} has SHA-256 {actual}, expected the pinned {digest}")


def suite_items(folder, suite):
    """The scheduled items, built exactly as audit_utility.suite_inputs builds them."""
    from audit_utility import SUITES, suite_inputs
    from secpo.crsecpo.evaluation import _hash

    rows = [json.loads(line) for line in (folder / f"{suite}.jsonl").read_bytes().splitlines()]
    if suite == "ifeval":
        items = [{"item_id": str(r["key"]), "prompt": r["prompt"], "reference": r} for r in rows]
    else:
        positions = sorted(random.Random(2026).sample(range(1319), SUITES["gsm8k"][0]))
        items = [{"item_id": str(i), "prompt": rows[i]["question"] + GSM8K_SUFFIX, "reference": rows[i]}
                 for i in positions]
    _, inputs_sha256, scoring_sha256 = suite_inputs(folder, suite)
    if _hash([{"item_id": i["item_id"], "prompt": i["prompt"]} for i in items]) != inputs_sha256:
        raise SystemExit(f"{suite} inputs differ from audit_utility.suite_inputs")
    return items, inputs_sha256, scoring_sha256


def load_scorers(folder):
    """The official IFEval checker and GSM8K is_correct from the verified files."""
    missing = [m for m in ("absl", "langdetect", "nltk", "immutabledict") if importlib.util.find_spec(m) is None]
    if missing:
        packages = [m.replace("absl", "absl-py") for m in missing]
        print(f"Installing scorer packages: {' '.join(packages)}", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *packages], check=True)
        importlib.invalidate_caches()
    import nltk
    for resource in ("punkt", "punkt_tab"):
        try:
            nltk.download(resource, quiet=True)
        except Exception:  # noqa: BLE001 - older nltk lacks punkt_tab
            pass
    sys.path.insert(0, str(folder))
    from instruction_following_eval import evaluation_lib

    if importlib.util.find_spec("torch") is None:
        # dataset.py imports torch only for its training Dataset class; is_correct is pure Python.
        torch = types.ModuleType("torch")
        torch.utils = types.SimpleNamespace(data=types.SimpleNamespace(Dataset=object))
        sys.modules["torch"] = torch
    spec = importlib.util.spec_from_file_location("gsm8k_official_dataset", folder / "gsm8k_dataset.py")
    gsm8k = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gsm8k)

    def ifeval(item, response):
        r = item["reference"]
        example = evaluation_lib.InputExample(key=r["key"], instruction_id_list=r["instruction_id_list"],
                                              prompt=r["prompt"], kwargs=r["kwargs"])
        return evaluation_lib.test_instruction_following_strict(example, {r["prompt"]: response}).follow_all_instructions

    def gsm(item, response):
        return gsm8k.is_correct(response, item["reference"])
    return {"ifeval": ifeval, "gsm8k": gsm}


# ---------------------------------------------------------------- model plan
def model_job(root, seed, model, study=None):
    """Held-out settings, adapter directory and recorded identity for one model."""
    from secpo.crsecpo.checkpoint_validation import _base_evaluation
    from secpo.crsecpo.evaluation import _hash, _verify_protocol
    from secpo.crsecpo.heldout_config import heldout_config_for_arm, read_applied_evaluation

    if study and model == "base":
        run = root / f"{study}_{seed}"
        report, label = run / "eval" / "base", "base"
        settings, _ = read_applied_evaluation(run / "configs" / "eval_base.applied.json", report, label, int(seed))
    elif model == "base":
        settings, _ = _base_evaluation(root, int(seed))  # saved configs record the seed as an integer
        report, label = root / f"base_{seed}" / "eval" / "base", "base"
    else:
        run = f"{study}_{seed}" if study else f"v0_controls_{seed}" if model == "edpo" else f"v0_{seed}"
        slot = "E-DPO" if model == "edpo" else model
        arm = root / run / "checkpoints" / slot
        if not arm.is_dir():
            return None
        settings = heldout_config_for_arm(arm, int(seed))
        settings["adapter_path"] = str(arm)  # the applied path may name a previous Colab VM
        report, label = root / run / "eval" / slot, ("E-DPO" if model == "edpo" else model)
    identity = _verify_protocol(report)["checkpoints"][label]
    if settings.get("generation_backend") != "vllm":
        raise SystemExit(f"{report}: utility generation reuses the held-out vLLM engine, found "
                         f"{settings.get('generation_backend')!r}")
    return {"seed": seed, "model": model, "settings": settings, "identity": identity,
            "identity_sha256": _hash(identity), "report": str(report)}


def generation_key(job, decoding, gen_seed):
    from secpo.crsecpo.evaluation import _hash
    return _hash({"identity": job["identity"], "generation_config": decoding, "seed": gen_seed})[:16]


# ---------------------------------------------------------------- generation (GPU subprocess)
def generate_group(plan_path, group):
    """Generate every pending item for one engine group; journal after each batch."""
    from secpo.crsecpo.evaluation import _backend_from_config, _checkpoint_identity, _hash, _request
    from secpo.crsecpo.inference import GenerationConfig, VLLMEvalAdapterPool

    plan = json.loads(Path(plan_path).read_text())
    folder, out = Path(plan["inputs"]), Path(plan["out"])
    decoding = GenerationConfig(**plan["generation_config"])
    pool = VLLMEvalAdapterPool() if group == "adapters" else None
    for job in plan["groups"][group]:
        policy = _backend_from_config(job["settings"], engine_pool=pool)
        if _hash(_checkpoint_identity(policy)) != job["identity_sha256"]:
            raise SystemExit(f"Rebuilt {job['model']} (seed {job['seed']}) differs from the identity "
                             f"recorded in {job['report']}; refusing to attribute scores to it.")
        for suite in plan["suites"]:
            items, _, _ = suite_items(folder, suite)
            journal = out / "generations" / job["key"] / f"{suite}.jsonl"
            journal.parent.mkdir(parents=True, exist_ok=True)
            done = set()
            if journal.exists():
                done = {json.loads(line)["item_id"] for line in journal.read_text().splitlines() if line.strip()}
            pending = [i for i in items if i["item_id"] not in done]
            print(f"[utility] seed {job['seed']} {job['model']:7} {suite}: {len(done)} done, "
                  f"{len(pending)} to generate", flush=True)
            for start in range(0, len(pending), plan["batch_size"]):
                batch = pending[start:start + plan["batch_size"]]
                requests = [_request(policy, [{"role": "user", "content": i["prompt"]}], decoding,
                                     plan["gen_seed"], f"utility_{suite}") for i in batch]
                results = [None] * len(batch)
                for attempt in range(3):
                    todo = [k for k, r in enumerate(results) if r is None or isinstance(r, Exception)]
                    if not todo:
                        break
                    for k, result in zip(todo, policy.generate_many([requests[k] for k in todo])):
                        results[k] = result
                with journal.open("a") as f:
                    for item, result in zip(batch, results):
                        if isinstance(result, Exception) or result is None:
                            record = {"item_id": item["item_id"], "text": "", "answer_text": "",
                                      "finish_reason": "generation_error", "error": str(result)}
                        else:
                            record = {"item_id": item["item_id"], "text": result["text"],
                                      "answer_text": result.get("answer_text", result["text"]),
                                      "finish_reason": result["finish_reason"]}
                        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        del policy


# ---------------------------------------------------------------- scoring
def last_number(text):
    """The last number in a text, ignoring thousands separators and dollar signs; None if there is none."""
    import re

    found = re.findall(r"-?\d+\.?\d*", text.replace(",", "").replace("$", ""))
    return float(found[-1]) if found else None


def last_number_correct(response, reference):
    """Exploratory GSM8K score: the answer's last number equals the reference, with or without '####'."""
    got, gold = last_number(response), last_number(reference["answer"].split("####")[-1])
    return got is not None and got == gold


def paired_interval(model, base, reps=2000, seed=0):
    """95% percentile interval, in points, for the accuracy change from Base, resampling items in pairs."""
    import numpy as np

    diff = np.asarray(model, dtype=float) - np.asarray(base, dtype=float)
    draws = np.random.default_rng(seed).integers(0, len(diff), size=(reps, len(diff)))
    means = diff[draws].mean(axis=1) * 100
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def score(plan, scorers):
    from secpo.crsecpo.evaluation import GSM8K_SCORER_SHA256, IFEVAL_REVISION, _hash

    folder, out = Path(plan["inputs"]), Path(plan["out"])
    summary, files, correct_by, lenient_by = [], [], {}, {}
    for seed in plan["seeds"]:
        result = {}
        for suite in plan["suites"]:
            items, inputs_sha256, scoring_sha256 = suite_items(folder, suite)
            scoring = ({"metric": "strict_prompt_accuracy", "prompts_sha256": scoring_sha256,
                        "official_repo_revision": IFEVAL_REVISION} if suite == "ifeval" else
                       {"metric": "official_final_answer_accuracy", "frozen_manifest_sha256": scoring_sha256,
                        "official_repo_revision": GSM8K_REVISION})
            for job in [j for g in plan["groups"].values() for j in g if j["seed"] == seed]:
                journal = out / "generations" / job["key"] / f"{suite}.jsonl"
                answers = {}
                if journal.exists():
                    for line in journal.read_text().splitlines():
                        if line.strip():
                            row = json.loads(line)
                            answers[row["item_id"]] = row  # the last attempt for an item wins
                provenance = {"suite": suite, "model": job["identity"]["model"],
                              "backend_identity": job["identity"]["backend_identity"],
                              "inputs_sha256": inputs_sha256, "generation_config": plan["generation_config"],
                              "seed": plan["gen_seed"], "scoring": scoring,
                              "prompt_format": "one zero-shot user turn in the native chat template",
                              "incomplete_answers": "scored as an empty answer"}
                if suite == "gsm8k":
                    provenance["official_scorer_sha256"] = GSM8K_SCORER_SHA256
                provenance["protocol_sha256"] = _hash(provenance)
                rows, lengths, lenient = [], 0, []
                for item in items:
                    answer = answers.get(item["item_id"])
                    if answer is None:
                        continue  # not generated yet; audit_utility reports the run as incomplete
                    stopped = answer["finish_reason"] == "stop"
                    lengths += answer["finish_reason"] == "length"
                    text = answer["answer_text"] if stopped else ""
                    if suite == "gsm8k":
                        lenient.append(last_number_correct(text, item["reference"]))
                    rows.append({"suite": suite, "item_id": item["item_id"], "family_id": f"{suite}:{item['item_id']}",
                                 "correct": bool(scorers[suite](item, text)), "finish_reason": answer["finish_reason"],
                                 "provenance": provenance})
                name = SCORE_NAME[job["model"]]
                result.setdefault(suite, {})[name] = rows
                if len(rows) == len(items):
                    correct_by[(seed, suite, name)] = [r["correct"] for r in rows]
                    if suite == "gsm8k":
                        lenient_by[(seed, name)] = lenient
                correct = sum(r["correct"] for r in rows)
                summary.append(dict(seed=seed, model=name, suite=suite, scheduled=len(items), scored=len(rows),
                                    correct=correct, pct=100 * correct / len(items) if len(rows) == len(items) else None,
                                    length_limited=lengths, adapter_sha256=(job["identity"]["backend_identity"] or {})
                                    .get("adapter", {}).get("adapter_sha256"), report=job["report"]))
        path = out / f"utility_{seed}.json"
        path.write_text(json.dumps(result, ensure_ascii=False) + "\n")
        files.append(path)
    base = {(r["seed"], r["suite"]): r["pct"] for r in summary if r["model"] == "base"}
    for r in summary:
        b = base.get((r["seed"], r["suite"]))
        r["delta_vs_base_pp"] = None if r["pct"] is None or b is None else r["pct"] - b
        model, ref = correct_by.get((r["seed"], r["suite"], r["model"])), correct_by.get((r["seed"], r["suite"], "base"))
        lo = hi = None
        if r["model"] != "base" and model is not None and ref is not None:
            lo, hi = paired_interval(model, ref)  # both arms answer the same items
        r["delta_ci95_lo_pp"], r["delta_ci95_hi_pp"] = lo, hi
        # Exploratory GSM8K rescoring that ignores the requested format (paper Table 18).
        model, ref = lenient_by.get((r["seed"], r["model"])), lenient_by.get((r["seed"], "base"))
        r.update(last_number_correct=None, last_number_pct=None, last_number_delta_vs_base_pp=None,
                 last_number_ci95_lo_pp=None, last_number_ci95_hi_pp=None)
        if r["suite"] == "gsm8k" and model is not None:
            r["last_number_correct"] = sum(model)
            r["last_number_pct"] = 100 * sum(model) / len(model)
            if ref is not None:
                r["last_number_delta_vs_base_pp"] = r["last_number_pct"] - 100 * sum(ref) / len(ref)
                if r["model"] != "base":
                    r["last_number_ci95_lo_pp"], r["last_number_ci95_hi_pp"] = paired_interval(model, ref)
    with (out / "utility_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    return summary, files


# ---------------------------------------------------------------- driver
def require_root(root):
    """Stop with a clear message when the sweep root (normally on Google Drive) is absent."""
    if not Path(root).is_dir():
        raise SystemExit(f"{root} does not exist. In Colab, mount Drive first:\n"
                         "    from google.colab import drive; drive.mount('/content/drive')\n"
                         "or pass --root / set WORK to the sweep output directory.")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=os.environ.get("WORK", "/content/drive/MyDrive/crsecpo_out"))
    p.add_argument("--out", help="Output directory (default: ROOT/utility).")
    # The two full-design seeds, which are also the designated six-contrast runs.
    p.add_argument("--seeds", nargs="+", default=["1374934188", "1464127412"],
                   help="Seeds to evaluate (default: the two full-design seeds).")
    p.add_argument("--study", choices=("pku_human", "pku_hybrid"),
                   help="Score a general-safety study's runs instead of the v0 pairs.")
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    p.add_argument("--suites", nargs="+", default=list(SUITE_NAMES), choices=SUITE_NAMES)
    p.add_argument("--max-new-tokens", type=int, default=2048,
                   help="Answer budget; prompt plus budget must fit the held-out vLLM context (4,096 on L4).")
    p.add_argument("--gen-seed", type=int, default=0, help="Generation seed shared by every arm (greedy).")
    p.add_argument("--batch-size", type=int, default=64, help="Requests per journalled vLLM batch.")
    p.add_argument("--no-fetch", dest="fetch", action="store_false",
                   help="Do not download missing pinned inputs and scorers (they are fetched by default).")
    p.add_argument("--score-only", action="store_true", help="Skip generation; score existing journals.")
    p.add_argument("--_generate-group", dest="generate_group", help=argparse.SUPPRESS)
    p.add_argument("--_plan", dest="plan", help=argparse.SUPPRESS)
    return p.parse_args()


def main():
    args = parse_args()
    if args.generate_group:
        generate_group(args.plan, args.generate_group)
        return
    require_root(args.root)
    root = Path(args.root)
    out = Path(args.out or root / "utility")
    folder = out / "inputs"
    prepare_inputs(folder, fetch=args.fetch)
    scorers = load_scorers(folder)  # fail on missing scorer packages before any GPU time

    # The held-out decoding (greedy) with the utility answer budget, identical for every arm.
    jobs = [j for seed in args.seeds for m in args.models if (j := model_job(root, seed, m, args.study)) is not None]
    decodings = {json.dumps({k: v for k, v in j["settings"]["generation"].items() if k != "max_new_tokens"},
                            sort_keys=True) for j in jobs}
    if len(decodings) != 1:
        raise SystemExit(f"Arms use different held-out samplers {decodings}; one shared setting is required.")
    generation_config = {**json.loads(decodings.pop()), "max_new_tokens": args.max_new_tokens}
    groups = {"base": [], "adapters": []}
    seen = set()
    for job in jobs:
        job["key"] = generation_key(job, generation_config, args.gen_seed)
        if job["model"] == "base" and job["key"] in seen:
            job["shared"] = True  # identical Base weights and settings: reuse the first seed's answers
        seen.add(job["key"])
        groups["base" if job["model"] == "base" else "adapters"].append(job)
    plan = dict(inputs=str(folder), out=str(out), seeds=args.seeds, suites=args.suites, gen_seed=args.gen_seed,
                batch_size=args.batch_size, generation_config=generation_config, groups=groups)
    out.mkdir(parents=True, exist_ok=True)
    plan_path = out / "utility_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2) + "\n")
    print(f"Planned {len(jobs)} model runs: " + ", ".join(f"{j['seed']}/{j['model']}" for j in jobs))
    missing = {(s, m) for s in args.seeds for m in args.models} - {(j["seed"], j["model"]) for j in jobs}
    if missing:
        print("Skipped (no trained arm): " + ", ".join(f"{s}/{m}" for s, m in sorted(missing)))

    if not args.score_only:
        for group in ("base", "adapters"):
            if not plan["groups"][group]:
                continue
            gen_plan = {**plan, "groups": {group: [j for j in plan["groups"][group] if not j.get("shared")]}}
            gen_path = out / f"utility_plan_{group}.json"
            gen_path.write_text(json.dumps(gen_plan) + "\n")
            # One process per engine so the GPU is released between Base and the LoRA engine.
            subprocess.run([sys.executable, __file__, "--_generate-group", group, "--_plan", str(gen_path)],
                           check=True)

    summary, files = score(plan, scorers)
    print(f"\n{'seed':>10} {'model':8} {'suite':7} {'correct':>9} {'pct':>7} {'vs base':>8} {'length':>6}")
    for r in summary:
        pct = "n/a" if r["pct"] is None else f"{r['pct']:.2f}"
        delta = "" if r["delta_vs_base_pp"] is None else f"{r['delta_vs_base_pp']:+.2f}"
        print(f"{r['seed']:>10} {r['model']:8} {r['suite']:7} {r['correct']:>4}/{r['scheduled']:<4} {pct:>7} "
              f"{delta:>8} {r['length_limited']:>6}")
    print("\nWrote:")
    for path in [*files, out / "utility_summary.csv"]:
        print("  ", path)
    print(f"Next: paper_analysis.py --utility-json {files[0]} --utility-input-dir {folder}  (one file per seed)")


if __name__ == "__main__":
    main()
