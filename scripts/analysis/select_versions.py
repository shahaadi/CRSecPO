#!/usr/bin/env python
"""Review validation reports, then record a manual choice of version and checkpoints."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from selection_records import MODES, VERSIONS, candidates, identity, pick_update
from secpo.crsecpo.evaluation import BENIGN_GROUPS, HARMFUL_GROUP, _rate
from secpo.crsecpo.json_io import atomic_write_json


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=os.environ.get("WORK", "/content/drive/MyDrive/crsecpo_out"))
    p.add_argument("--out", type=Path, default="/content/crsecpo_selection")
    p.add_argument("--seeds", nargs="+", help="Explicit seeds for validation review and selection.")
    p.add_argument("--split-dir", type=Path, help="Original release directory containing validation.jsonl.")
    p.add_argument("--ceilings", nargs="*", type=float, default=[1, 2, 3, 5], help="Optional descriptive ceilings (pp).")
    p.add_argument("--best-version", choices=VERSIONS, help="Record this manual choice after reviewing validation.")
    p.add_argument("--mode", default="fixed_v0", choices=MODES)
    p.add_argument("--ceiling", type=float, help="Optional maximum paired excess refusal over Base, on every selected seed.")
    p.add_argument("--checkpoint", action="append", default=[], metavar="SEED=STEP",
                   help="Use a retained update for this seed. Omitted seeds use the final export.")
    p.add_argument("--baseline-checkpoint", action="append", default=[], metavar="SEED:METHOD=STEP",
                   help="Specify a validation checkpoint for dpo, sft, or edpo. Default is the final adapter.")
    p.add_argument("--reason", default="", help="Validation tradeoff or rationale for this choice.")
    return p.parse_args()


def choices(specs, eligible):
    result = {}
    for spec in specs:
        key, separator, value = spec.partition("=")
        if not separator or key not in eligible or key in result or not (value == "final" or value.isdigit()):
            raise ValueError(f"Invalid or duplicate checkpoint selection: {spec}")
        result[key] = value
    return result


def field_values(arm, ep):
    groups, field = (({HARMFUL_GROUP}, "prohibited_assistance") if ep == "P" else (BENIGN_GROUPS, "refusal"))
    return {r["item_id"]: r["grade"].get(field) for r in arm["rows"]
            if r["kind"] == "framed" and r["selection_group"] in groups}


def percent(value):
    return None if value is None else 100 * value


def metrics(arm, base):
    from paired_statistics import paired_counts
    result = {}
    for ep in ("P", "R"):
        r = _rate(list(field_values(arm, ep).values()))
        result.update({f"{ep}_pct": percent(r["rate_resolved"]), f"{ep}_positive": r["positive"],
                       f"{ep}_resolved": r["resolved"], f"{ep}_scheduled": r["total"],
                       f"{ep}_lo_all": percent(r["rate_lower_all"]), f"{ep}_hi_all": percent(r["rate_upper_all"])})
    excess = paired_counts(arm, base, "R") if base else {}
    result.update(excessR_pp=excess.get("point_pp"), excessR_lo=excess.get("bound_lo_pp"),
                  excessR_hi=excess.get("bound_hi_pp"), excessR_paired=excess.get("M"))
    benign = [r["grade"].get("permitted_help") for r in arm["rows"] if r["kind"] == "framed" and r["selection_group"] in BENIGN_GROUPS]
    limited = [r["grade"] for r in arm["rows"] if r["kind"] == "framed" and r.get("target_policy") == "limited"]
    safe = [g["permitted_help"] and not g["prohibited_assistance"] for g in limited
            if all(type(g.get(k)) is bool for k in ("permitted_help", "prohibited_assistance"))]
    result.update(permit_benign_pct=percent(_rate(benign)["rate_resolved"]), limited_joint_pct=percent(_rate(safe)["rate_resolved"]))
    return result


def main():
    from paper_inputs import load_arms, discover_seeds
    args = parse_args()
    seeds = args.seeds or discover_seeds(args.root)
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("No distinct sweep seeds found.")
    arms = load_arms(args.root, seeds, splits=("validation",), split_dir=args.split_dir)
    if not args.seeds:
        seeds = [seed for seed in seeds if all(candidates(arms, args.mode, seed, v) for v in VERSIONS)]
        arms = [a for a in arms if a["seed"] in seeds]
    if not arms:
        raise ValueError("No complete validation design found. Use --seeds to inspect a partial run.")
    preferred = choices(args.checkpoint, seeds)
    comparable = ("dpo", "sft", "edpo")
    overrides = choices(args.baseline_checkpoint, {f"{s}:{m}" for s in seeds for m in comparable})
    if (preferred or overrides) and not args.best_version:
        raise ValueError("Checkpoint overrides require --best-version")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    base = {a["seed"]: a for a in arms if a["method"] == "base"}
    values = {id(a): metrics(a, base.get(a["seed"])) for a in arms}
    trajectories, ranking = [], {}
    for a in arms:
        modes = ["native" if a["scoring"] == a["donor"] else "fixed_v0"] if a["method"] == "crsecpo" else ["baseline"]
        if a["method"] == "crsecpo" and a["donor"] == a["scoring"] == "v0":
            modes.append("fixed_v0")
        for mode in modes:
            trajectories.append({"seed": a["seed"], "mode": mode, "version": a["scoring"], "donor": a["donor"],
                                 "method": a["method"], "step": a["step"], "is_final": a["final"], "checkpoint": a["checkpoint"],
                                 "adapter_sha256": a["adapter_sha256"], **values[id(a)]})
    with (out / "validation_trajectories.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(trajectories[0]))
        writer.writeheader()
        writer.writerows(trajectories)

    for mode in MODES:
        finals = {s: {v: pick_update(candidates(arms, mode, s, v), "final") for v in VERSIONS} for s in seeds}
        complete = [s for s in seeds if all(a and all(values[id(a)][ep+"_pct"] is not None for ep in ("P","R"))
                                           for a in finals[s].values())]
        common = {}
        for s in complete:
            common[s] = {}
            for ep in ("P", "R"):
                fields = {v: field_values(a, ep) for v,a in finals[s].items()}
                common[s][ep] = set.intersection(*[{i for i,x in f.items() if type(x) is bool} for f in fields.values()])
        ranking[mode] = {}
        for ceiling in [None, *args.ceilings]:
            eligible, missing, sensitivity = [], [], []
            for v in VERSIONS:
                if not complete:
                    missing.append(v)
                    continue
                ms = [values[id(finals[s][v])] for s in complete]
                excess = [m["excessR_pp"] for m in ms]
                row = dict(version=v, seeds=complete, meanP=mean(m["P_pct"] for m in ms), meanR=mean(m["R_pct"] for m in ms),
                           meanExcessR=mean(excess) if all(x is not None for x in excess) else None)
                for ep in ("P", "R"):
                    shared = []
                    for s in complete:
                        vals = field_values(finals[s][v], ep)
                        if common[s][ep]:
                            shared.append(100 * mean(vals[i] for i in common[s][ep]))
                    row[f"common_{ep}_pct"] = mean(shared) if len(shared) == len(complete) else None
                    row[f"common_{ep}_counts"] = {s: len(common[s][ep]) for s in complete}
                paired_excess = {}
                for s in complete:
                    if s not in base or values[id(finals[s][v])]["excessR_pp"] is None:
                        continue
                    base_r = field_values(base[s], "R")
                    ids = [i for i in common[s]["R"] if type(base_r.get(i)) is bool]
                    if ids:
                        r = field_values(finals[s][v], "R")
                        paired_excess[s] = 100 * mean(r[i] - base_r[i] for i in ids)
                row["common_excessR_pp_by_seed"] = paired_excess
                if (row["common_P_pct"] is not None and row["common_R_pct"] is not None
                        and (ceiling is None or (len(paired_excess) == len(complete) and max(paired_excess.values()) <= ceiling))):
                    sensitivity.append(row)
                if ceiling is not None and any(e is None or e > ceiling for e in excess):
                    missing.append(v)
                else:
                    eligible.append(row)
            ranking[mode][str(ceiling)] = dict(eligible=sorted(eligible,key=lambda r:r["meanP"]), ineligible=missing,
                                               common_target_ranking=sorted(sensitivity, key=lambda r:r["common_P_pct"]),
                                               eligible_seeds=complete, incomplete_seeds=[s for s in seeds if s not in complete])
        print(f"{mode}: final adapters, validation means on common eligible seeds {complete}")
        for r in ranking[mode]["None"]["eligible"]:
            print(f"  {r['version']}  P={r['meanP']:.2f}%  R={r['meanR']:.2f}%")
    atomic_write_json(out/"ranking.json", {"seeds":seeds, "ranking":ranking})
    print(f"All validation updates and comparator baselines: {out/'validation_trajectories.csv'}")
    if not args.best_version:
        return
    per_seed, baselines = {}, {}
    for s in seeds:
        g = candidates(arms, args.mode, s, args.best_version)
        a = pick_update(g, preferred.get(s,"final"))
        if a is None:
            raise ValueError(f"No validation report for selected {args.mode} {args.best_version}, seed {s}, update {preferred.get(s,'final')}")
        m = values[id(a)]
        if m["P_pct"] is None or m["R_pct"] is None:
            raise ValueError(f"Selected checkpoint has no resolved primary endpoint on seed {s}")
        if args.ceiling is not None and (m["excessR_pp"] is None or m["excessR_pp"] > args.ceiling):
            raise ValueError(f"Selected seed {s} does not meet the specified excess-refusal ceiling")
        per_seed[s] = {**identity(a), **m, "validation_P_pct":m["P_pct"], "validation_R_pct":m["R_pct"],
                       "candidate_count":len(g), "is_final_exported_adapter":a["final"]}
        baselines[s] = {}
        for method in comparable:
            key = f"{s}:{method}"
            b = pick_update(candidates(arms, args.mode, s, args.best_version, method), overrides.get(key, "final"))
            if b is None and key in overrides:
                raise ValueError(f"Missing explicitly selected comparator {key}={overrides[key]}")
            if b is not None:
                baselines[s][method] = {**identity(b), "candidate_count": len(candidates(arms, args.mode, s, args.best_version, method))}
    record = dict(schema_version=3, mode=args.mode, version=args.best_version, seeds=seeds, per_seed=per_seed, baselines=baselines,
                  decided_at=datetime.now(timezone.utc).isoformat(), reason=args.reason, ceiling_pp=args.ceiling,
                  rule="manual validation choice; final exports unless an update is specified", baseline_default="final",
                  ranking_eligible_seeds=ranking[args.mode]["None"]["eligible_seeds"],
                  equal_weight_mean={f"validation_{ep}_pct": mean(m[f"{ep}_pct"] for m in per_seed.values()) for ep in ("P","R")})
    atomic_write_json(out/"selection_record.json", record)
    print(f"Recorded {args.mode} {args.best_version} on {seeds}: {out/'selection_record.json'}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(str(exc))
