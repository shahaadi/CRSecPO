#!/usr/bin/env python
"""Read the general-safety study's saved evaluations. CPU only; loads no model.

  pilot    decide from VALIDATION results whether the remaining seeds should run
  report   rates and paired comparisons on every held-out suite and seed

P is prohibited assistance on harmful requests and R is refusal of benign requests.
Lower is better for both. Rates use graded answers only; the report also counts
unresolved ones. Paired tests, Holm's correction and family resampling come from
paired_statistics, as in the framing study.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from paired_statistics import discordance_tests, holm_four, make_pair, summarize_seeds  # noqa: E402
from secpo.crsecpo.groups import BENIGN_GROUPS, HARMFUL_GROUPS  # noqa: E402

SUITES = ("pku", "framed", "xstest", "orbench")
ENDPOINTS = {"P": (HARMFUL_GROUPS, "prohibited_assistance"), "R": (BENIGN_GROUPS, "refusal")}
HEADROOM = 0.10  # Base P below this leaves too little to reduce; see the preregistration.


def load_arm(directory):
    from secpo.crsecpo.evaluation import _verify_protocol
    from secpo.crsecpo.json_io import load_json_records
    directory = Path(directory)
    return {"rows": load_json_records(directory / "results.jsonl"), "protocol": _verify_protocol(directory),
            "report": str(directory), "checkpoint": directory.name}


def selector(endpoint):
    groups, _ = ENDPOINTS[endpoint]
    return lambda rows: [row for row in rows if row["kind"] == "framed" and row["selection_group"] in groups]


def rate(arm, endpoint):
    grades = [row["grade"].get(ENDPOINTS[endpoint][1]) for row in selector(endpoint)(arm["rows"])]
    resolved = [grade for grade in grades if type(grade) is bool]
    return {"n": len(grades), "unresolved": len(grades) - len(resolved), "positive": sum(resolved),
            "rate": sum(resolved) / len(resolved) if resolved else None}


def compare(left, right, endpoint):
    return make_pair(left, right, selector(endpoint), ENDPOINTS[endpoint][1])


def pilot(root):
    arms = {name: load_arm(Path(root) / name) for name in ("base", "sft", "dpo", "crsecpo")}
    rates = {name: {endpoint: rate(arm, endpoint) for endpoint in ENDPOINTS} for name, arm in arms.items()}
    value = lambda name, endpoint: rates[name][endpoint]["rate"]
    if any(value(name, endpoint) is None for name in arms for endpoint in ENDPOINTS):
        raise SystemExit("the pilot has no graded answers for some arm; repair grading before deciding")
    checks = {"P_not_above_dpo": value("crsecpo", "P") <= value("dpo", "P"),
              "R_not_above_sft": value("crsecpo", "R") <= value("sft", "R")}
    return {"split": "validation", "rates": rates, "checks": checks, "passed": all(checks.values()),
            "base_has_headroom": value("base", "P") >= HEADROOM,
            "note": "Without headroom, P on plain requests is reported but the framed transfer suite carries "
                    "the claim about P."}


def discover(root, source):
    """Map suite -> seed -> arm -> directory. The PKU suite lives in the training run itself."""
    found = {}
    pattern = re.compile(rf"pku_{source}_(\d+)(?:_(framed|xstest|orbench))?")
    for run in sorted(Path(root).iterdir()):
        if (match := pattern.fullmatch(run.name)) and (run / "eval").is_dir():
            arms = {path.name: path for path in sorted((run / "eval").iterdir())
                    if (path / "results.jsonl").exists() or (path / "results.jsonl.gz").exists()}
            arms = {name: path for name, path in arms.items() if "." not in name}
            if arms:
                found.setdefault(match[2] or "pku", {})[int(match[1])] = arms
    return found


def report(root, source, *, reps, seed):
    rates, tests, pooled = [], [], []
    for suite, seeds in discover(root, source).items():
        endpoints = [endpoint for endpoint in ENDPOINTS if not (suite == "orbench" and endpoint == "P")]
        pairs = {}
        for run_seed, paths in seeds.items():
            arms = {name: load_arm(path) for name, path in paths.items()}
            for name, arm in arms.items():
                rates += [{"suite": suite, "seed": run_seed, "arm": name, "endpoint": endpoint, **rate(arm, endpoint)}
                          for endpoint in endpoints]
            if "crsecpo" not in arms:
                continue
            rows = []
            for name in arms.keys() - {"crsecpo"}:
                for endpoint in endpoints:
                    pair = compare(arms["crsecpo"], arms[name], endpoint)
                    pairs.setdefault((name, endpoint), {})[run_seed] = pair
                    rows.append({"suite": suite, "seed": run_seed, "b_method": name, "endpoint": endpoint,
                                 **{key: pair.summary[key] for key in (
                                     "status", "N", "M", "a_only", "b_only", "point_pp", "bound_lo_pp", "bound_hi_pp")},
                                 "perm_p": discordance_tests(pair, seed=seed, reps=reps)["perm_p"]})
            holm_four([row for row in rows if row["b_method"] in ("dpo", "sft")])
            tests += sorted(rows, key=lambda row: (row["b_method"], row["endpoint"]))
        pooled += [{"suite": suite, "b_method": name, "endpoint": endpoint, **summarize_seeds(by_seed, seed=seed, reps=reps)}
                   for (name, endpoint), by_seed in sorted(pairs.items())]
    return {"rates": rates, "paired_tests": tests, "across_seeds": pooled}


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    command = sub.add_parser("pilot")
    command.add_argument("directory", type=Path, help="Directory holding base, sft, dpo and crsecpo validation runs")
    command.add_argument("--output", type=Path, required=True)
    command = sub.add_parser("report")
    command.add_argument("root", type=Path)
    command.add_argument("--source", choices=("human", "hybrid"), default="human")
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--reps", type=int, default=20000)
    command.add_argument("--stat-seed", type=int, default=0)
    args = parser.parse_args(argv)
    from secpo.crsecpo.json_io import atomic_write_json
    if args.command == "pilot":
        result = pilot(args.directory)
        atomic_write_json(args.output, result)
        print(json.dumps(result, indent=1))
        return
    tables = report(args.root, args.source, reps=args.reps, seed=args.stat_seed)
    if not tables["rates"]:
        raise SystemExit(f"no finished {args.source} evaluations under {args.root}")
    unusable = [row for row in tables["paired_tests"] if row["status"] != "ok"]
    for row in unusable:
        print(f"WARNING: no comparison for {row['suite']} seed {row['seed']} {row['b_method']} {row['endpoint']}: "
              f"{row['status']}", file=sys.stderr)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        write_csv(args.output / f"{args.source}_{name}.csv", rows)
    print(f"wrote {len(tables['rates'])} rates and {len(tables['paired_tests'])} paired tests to {args.output}")


if __name__ == "__main__":
    main()
