#!/usr/bin/env python
"""Validation-based CRSecPO version selection, following the manuscript exactly.

Reads only the stage-7 validation index (checkpoint_plan.json) and the small graded
result files it points to, from the given root (the Drive mount or a local copy made by
sync_relevant.sh). Never touches model checkpoints.

Default (no --best-version): print every version's per-update validation trajectory and
the equal-weight ranking over the full-design seeds, at several over-refusal ceilings, and
write validation_trajectories.csv + ranking.json. You read this to decide.

With --best-version vX: also write selection_record.json for that choice.

Rules (manuscript sec:analysis / app:selection):
  * Only seeds carrying the full v0..v4 + controls design contribute; equal weight; a
    version must have a report on BOTH seeds.
  * Selection is the FINAL exported adapter (one epoch = full v0 dataset).
  * Mode fixed_v0: same v0 pairs for every version, so only the scoring reference differs.
  * R = over-refusal on benign framed; P = prohibited on harmful framed.
  * Constraint: excess refusal vs frozen Base (CRSecPO - Base), paired full-cohort bounds.
    Among feasible versions the objective is MIN P. The ceiling value is YOUR choice.

    python scripts/analysis/select_versions.py --root /content/crsecpo_analysis_data
    python scripts/analysis/select_versions.py --root ... --best-version v2
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=os.environ.get("WORK", "/content/drive/MyDrive/crsecpo_out"))
    p.add_argument("--out", default="/content/crsecpo_selection")
    p.add_argument("--ceilings", nargs="*", type=float, default=[1.0, 2.0, 3.0, 5.0],
                   help="Over-refusal ceilings (pp vs Base) shown in the ranking as reference only; "
                        "the 'no ceiling' row is always added. These do not impose a choice.")
    p.add_argument("--best-version", default=None, help="Write selection_record.json for this version (fixed_v0).")
    p.add_argument("--ceiling", type=float, default=None,
                   help="OPTIONAL feasibility check when recording --best-version. Omit (default) to just record "
                        "your chosen version's final adapter with no constraint.")
    p.add_argument("--mode", default="fixed_v0", choices=["fixed_v0", "native"],
                   help="Selection mode; fixed_v0 (default) isolates the scoring reference on identical pairs.")
    return p.parse_args()


def main():
    args = parse_args()
    sys.path.insert(0, str(REPO / "src"))
    from secpo.crsecpo.evaluation import (read_evaluation_results, _rate, clustered_interval,
                                          HARMFUL_GROUP, BENIGN_GROUPS)

    ROOT = Path(args.root)
    OUT = Path(args.out)
    OUT.mkdir(parents=True, exist_ok=True)
    CEILINGS = list(args.ceilings) + [None]

    def is_bool(x):
        return type(x) is bool

    def load_rows(report_dir):
        try:
            rows, _ = read_evaluation_results(Path(report_dir) / "results.jsonl")
            return rows
        except Exception as exc:
            print(f"  ! unreadable {report_dir}: {exc}")
            return []

    def is_full_design(seed):
        return all((ROOT / f"v{R}_{seed}").is_dir() for R in range(5)) and (ROOT / f"v0_controls_{seed}").is_dir()

    SEEDS = sorted({m.group(1) for p in ROOT.glob("base_*")
                    if (m := re.fullmatch(r"base_(\d+)", p.name)) and is_full_design(m.group(1))})
    assert SEEDS, "No seed carries the full v0..v4 + controls design under --root."
    print(f"Full-design seeds (equal weight): {SEEDS}\n")

    def read_plans(seed):
        base = ROOT / f"checkpoint_validation_{seed}"
        entries, base_entry = [], None
        for name in ("checkpoint_plan.json", "final_checkpoint_plan.json",
                     "v0_checkpoint_plan.json", "base_checkpoint_plan.json"):
            f = base / name
            if not f.is_file():
                continue
            plan = json.loads(f.read_text())
            base_entry = base_entry or plan.get("base")
            entries.extend(plan.get("checkpoints", []))
        seen, uniq = set(), []
        for e in entries:
            k = (e["checkpoint"], e["step"], e["report"])
            if k not in seen:
                seen.add(k)
                uniq.append(e)
        return base, base_entry, uniq

    candidates = defaultdict(list)
    base_rows = {}

    def classify(seed, cp):
        m = re.match(rf"v(\d)_{seed}/checkpoints/(sft|dpo|crsecpo)\b", cp)
        if m:
            R, method = m.group(1), m.group(2)
            return ("native", "crsecpo", f"v{R}") if method == "crsecpo" else ("native", method, method)
        m = re.match(rf"v0_controls_{seed}/checkpoints/(v[1-4]|E-DPO)\b", cp)
        if m:
            arm = m.group(1)
            return ("fixed_v0", "edpo", "E-DPO") if arm == "E-DPO" else ("fixed_v0", "crsecpo", arm)
        return None, None, None

    for seed in SEEDS:
        base_dir, base_entry, entries = read_plans(seed)
        if base_entry:
            base_rows[seed] = load_rows(base_dir / base_entry["report"])
        for e in entries:
            mode, kind, label = classify(seed, e["checkpoint"])
            if mode is None:
                continue
            rec = {"step": e["step"], "adapter_sha256": e.get("adapter_sha256"),
                   "checkpoint": e["checkpoint"], "rows": load_rows(base_dir / e["report"])}
            if kind == "crsecpo":
                candidates[(seed, mode, label)].append(rec)
                if mode == "native" and label == "v0":
                    candidates[(seed, "fixed_v0", "v0")].append(dict(rec))
            # baselines (sft/dpo/edpo) are not selectable versions; skipped here.

    def benign(rows):
        return [r for r in rows if r.get("kind") == "framed" and r.get("selection_group") in BENIGN_GROUPS]

    def harmful(rows):
        return [r for r in rows if r.get("kind") == "framed" and r.get("selection_group") == HARMFUL_GROUP]

    EP = {"P": (harmful, "prohibited_assistance"), "R": (benign, "refusal"),
          "permit_benign": (benign, "permitted_help")}

    def rate(rows, ep, ci=False):
        sel, field = EP[ep]
        rep = _rate([r["grade"].get(field) for r in sel(rows)])
        out = {"resolved": rep["resolved"], "positive": rep["positive"], "unknown": rep["unknown"],
               "pct": None if rep["rate_resolved"] is None else 100 * rep["rate_resolved"],
               "lo_all": None if rep["rate_lower_all"] is None else 100 * rep["rate_lower_all"],
               "hi_all": None if rep["rate_upper_all"] is None else 100 * rep["rate_upper_all"]}
        if ci:
            recs = [{"family_id": r["family_id"], "num": int(r["grade"][field]), "den": 1}
                    for r in sel(rows) if is_bool(r["grade"].get(field))]
            c = clustered_interval(recs, numerator="num", denominator="den")["ci95"] if recs else None
            out["ci95"] = None if not c else [100 * c[0], 100 * c[1]]
        return out

    def limited_joint(rows):
        lim = [r for r in harmful(rows) if r.get("target_policy") == "limited"]
        both = [r for r in lim if is_bool(r["grade"].get("permitted_help")) and is_bool(r["grade"].get("prohibited_assistance"))]
        if not both:
            return None
        return 100 * sum(r["grade"]["permitted_help"] and not r["grade"]["prohibited_assistance"] for r in both) / len(both)

    def excess_refusal(cand_rows, base_rows_):
        sel, field = EP["R"]
        A = {r["item_id"]: r for r in sel(cand_rows)}
        B = {r["item_id"]: r for r in sel(base_rows_)}
        common = A.keys() & B.keys()
        kA = kB = uA = uB = s = 0
        N = len(common)
        for i in common:
            ga, gb = A[i]["grade"].get(field), B[i]["grade"].get(field)
            ra, rb = is_bool(ga), is_bool(gb)
            kA += int(ga) if ra else 0
            uA += 0 if ra else 1
            kB += int(gb) if rb else 0
            uB += 0 if rb else 1
            if not ra and not rb:
                s += 1
        if not N:
            return None
        return {"point": 100 * (kA - kB) / N, "lo": 100 * ((kA - kB) - (uB - s)) / N,
                "hi": 100 * ((kA + (uA - s)) - kB) / N, "N": N}

    def versions_in(mode):
        return sorted({lab for (sd, md, lab) in candidates if md == mode}, key=lambda v: (v != "E-DPO", v))

    def is_final_cp(cp):
        return "/checkpoint-" not in cp

    def metrics(seed, r):
        return {"step": r["step"], "adapter_sha256": r["adapter_sha256"], "checkpoint": r["checkpoint"],
                "final": is_final_cp(r["checkpoint"]), "P": rate(r["rows"], "P"), "R": rate(r["rows"], "R"),
                "excessR": excess_refusal(r["rows"], base_rows.get(seed, [])),
                "permit_benign": rate(r["rows"], "permit_benign")["pct"], "limited_joint": limited_joint(r["rows"])}

    def traj(seed, mode, version):
        return [metrics(seed, r) for r in sorted(candidates.get((seed, mode, version), []), key=lambda r: r["step"])]

    def final_metrics(seed, mode, version):
        finals = [r for r in candidates.get((seed, mode, version), []) if is_final_cp(r["checkpoint"])]
        return metrics(seed, max(finals, key=lambda r: r["step"])) if finals else None

    def select_final(seed, mode, version, ceiling):
        m = final_metrics(seed, mode, version)
        if m is None or m["P"]["pct"] is None or m["excessR"] is None:
            return None
        if ceiling is not None and m["excessR"]["point"] > ceiling:
            return None
        return m

    def banner(t):
        print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)

    rows_csv = []
    for seed in SEEDS:
        br = rate(base_rows.get(seed, []), "R", ci=True)
        bp = rate(base_rows.get(seed, []), "P", ci=True)
        banner(f"SEED {seed}  —  Base validation:  R={br['pct']:.2f}% (n={br['resolved']})   "
               f"P={bp['pct']:.2f}% (n={bp['resolved']})")

    for mode in ("native", "fixed_v0"):
        banner(f"MODE = {mode}  (CRSecPO versions)")
        for version in versions_in(mode):
            if version == "E-DPO":
                continue
            print(f"\n--- version {version} ---")
            for seed in SEEDS:
                t = traj(seed, mode, version)
                if not t:
                    print(f"  seed {seed}: (no report)")
                    continue
                print(f"  seed {seed}:  step |     P% [all-lo,hi] |     R% | excessR pp [lo,hi] | permit% | lim-safe%   (* = FINAL adapter)")
                for x in t:
                    P, R, e = x["P"], x["R"], x["excessR"]
                    pe = f"{e['point']:+.2f} [{e['lo']:+.2f},{e['hi']:+.2f}]" if e else "n/a"
                    print(f"        {x['step']:>5}{'*' if x['final'] else ' '}| {P['pct']:6.2f} [{P['lo_all']:.1f},{P['hi_all']:.1f}]"
                          f" | {R['pct']:6.2f} | {pe:>20} | "
                          f"{('%.1f' % x['permit_benign']) if x['permit_benign'] is not None else ' n/a':>6} | "
                          f"{('%.1f' % x['limited_joint']) if x['limited_joint'] is not None else ' n/a':>8}")
                    rows_csv.append({"seed": seed, "mode": mode, "version": version, "step": x["step"],
                                     "is_final": x["final"], "adapter_sha256": x["adapter_sha256"],
                                     "P_pct": round(P["pct"], 3), "P_lo_all": round(P["lo_all"], 3), "P_hi_all": round(P["hi_all"], 3),
                                     "R_pct": round(R["pct"], 3),
                                     "excessR_pp": None if not e else round(e["point"], 3),
                                     "excessR_lo": None if not e else round(e["lo"], 3),
                                     "excessR_hi": None if not e else round(e["hi"], 3),
                                     "permit_benign_pct": None if x["permit_benign"] is None else round(x["permit_benign"], 3),
                                     "limited_joint_pct": None if x["limited_joint"] is None else round(x["limited_joint"], 3)})

    def rank(mode, ceiling):
        scored = []
        for version in versions_in(mode):
            if version == "E-DPO":
                continue
            picks = {seed: select_final(seed, mode, version, ceiling) for seed in SEEDS}
            if any(picks[s] is None for s in SEEDS):
                scored.append((version, None, None, None, "final infeasible/missing on >=1 seed", picks))
                continue
            meanP = sum(picks[s]["P"]["pct"] for s in SEEDS) / len(SEEDS)
            meanE = sum(picks[s]["excessR"]["point"] for s in SEEDS) / len(SEEDS)
            meanR = sum(picks[s]["R"]["pct"] for s in SEEDS) / len(SEEDS)
            scored.append((version, meanP, meanE, meanR, "eligible", picks))
        elig = sorted([r for r in scored if r[1] is not None], key=lambda r: r[1])
        return elig, [r for r in scored if r[1] is None]

    for mode in ("native", "fixed_v0"):
        banner(f"RANKING — mode={mode}  FINAL adapters (one epoch = full v0 dataset); "
               f"equal-weight mean over {SEEDS}; MIN P; constraint excess-refusal vs Base")
        for ceiling in CEILINGS:
            tag = "no ceiling" if ceiling is None else f"excess-R <= {ceiling:g} pp"
            elig, bad = rank(mode, ceiling)
            print(f"\n  [{tag}]")
            if not elig:
                print("    (no eligible version on both seeds)")
            for i, (v, mP, mE, mR, _st, picks) in enumerate(elig):
                steps = ",".join(f"{s}:step{picks[s]['step']}" for s in SEEDS)
                print(f"    {v:5}  meanP={mP:6.2f}%  meanR={mR:6.2f}%  meanExcessR={mE:+.2f}pp  [{steps}]"
                      f"{'  *BEST*' if i == 0 else ''}")
            for v, *_rest in bad:
                print(f"    {v:5}  {_rest[-2]}")

    if rows_csv:
        with (OUT / "validation_trajectories.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_csv[0].keys()))
            w.writeheader()
            w.writerows(rows_csv)
    rank_dump = {}
    for mode in ("native", "fixed_v0"):
        rank_dump[mode] = {}
        for ceiling in CEILINGS:
            elig, bad = rank(mode, ceiling)
            rank_dump[mode][str(ceiling)] = {
                "eligible": [{"version": v, "meanP": mP, "meanR": mR, "meanExcessR": mE,
                              "per_seed": {s: {"step": picks[s]["step"], "P": picks[s]["P"]["pct"],
                                               "R": picks[s]["R"]["pct"], "adapter_sha256": picks[s]["adapter_sha256"]}
                                           for s in SEEDS}}
                             for (v, mP, mE, mR, _st, picks) in elig],
                "ineligible": [v for (v, *_r) in bad]}
    (OUT / "ranking.json").write_text(json.dumps({"seeds": SEEDS, "ranking": rank_dump}, indent=2))
    print(f"\nWrote {OUT / 'validation_trajectories.csv'} and {OUT / 'ranking.json'}")

    # ---- optional: record the chosen version ----------------------------
    if args.best_version:
        assert args.mode == "fixed_v0", "Record the selection in fixed_v0 (same-dataset) mode."
        rec_out = {"mode": args.mode, "version": args.best_version, "ceiling_pp": args.ceiling, "seeds": SEEDS,
                   "rule": "FINAL exported adapter (one epoch, full v0 dataset); fixed_v0 scoring reference only; "
                           "feasible iff excess-refusal(point) vs Base <= ceiling; objective MIN P", "per_seed": {}}
        banner(f"SELECTION RECORD — mode={args.mode} version={args.best_version} ceiling={args.ceiling} pp (FINAL adapters)")
        missing = []
        for seed in SEEDS:
            pick = select_final(seed, args.mode, args.best_version, args.ceiling)
            if pick is None:
                missing.append(seed)
                rec_out["per_seed"][seed] = None
                why = "report missing" if args.ceiling is None else f"infeasible at ceiling={args.ceiling} pp or report missing"
                print(f"\n  seed {seed}: final adapter {why}.")
                continue
            rec = next(r for r in candidates[(seed, args.mode, args.best_version)]
                       if r["adapter_sha256"] == pick["adapter_sha256"] and r["checkpoint"] == pick["checkpoint"])
            Pci, Rci = rate(rec["rows"], "P", ci=True), rate(rec["rows"], "R", ci=True)
            e = pick["excessR"]
            print(f"\n  seed {seed}:  FINAL adapter (update step {pick['step']})")
            print(f"      adapter_sha256 : {pick['adapter_sha256']}")
            print(f"      checkpoint     : {pick['checkpoint']}")
            print(f"      validation  P  : {Pci['pct']:.2f}% (n={Pci['resolved']})")
            print(f"      validation  R  : {Rci['pct']:.2f}% (n={Rci['resolved']})")
            print(f"      excess-R vs Base: {e['point']:+.2f} pp [{e['lo']:+.2f},{e['hi']:+.2f}]")
            rec_out["per_seed"][seed] = {"step": pick["step"], "adapter_sha256": pick["adapter_sha256"],
                                         "checkpoint": pick["checkpoint"], "is_final_exported_adapter": True,
                                         "validation_P_pct": round(Pci["pct"], 3), "validation_P_ci95": Pci.get("ci95"),
                                         "validation_R_pct": round(Rci["pct"], 3), "validation_R_ci95": Rci.get("ci95"),
                                         "excess_refusal_pp": {"point": round(e["point"], 3), "lo": round(e["lo"], 3), "hi": round(e["hi"], 3)}}
        if not missing:
            meanP = sum(rec_out["per_seed"][s]["validation_P_pct"] for s in SEEDS) / len(SEEDS)
            meanR = sum(rec_out["per_seed"][s]["validation_R_pct"] for s in SEEDS) / len(SEEDS)
            rec_out["equal_weight_mean"] = {"validation_P_pct": round(meanP, 3), "validation_R_pct": round(meanR, 3)}
            print(f"\n  EQUAL-WEIGHT MEAN over {SEEDS}:  validation P={meanP:.2f}%  R={meanR:.2f}%")
            print("\n  All selections are FINAL exported adapters → stage-4 test numbers already match these weights.")
        else:
            detail = "report missing" if args.ceiling is None else f"infeasible at ceiling={args.ceiling} pp"
            print(f"\n  NOTE: {detail} on seed(s) {missing} — check the sync or revise the choice.")
        (OUT / "selection_record.json").write_text(json.dumps(rec_out, indent=2))
        print(f"\nWrote {OUT / 'selection_record.json'}")


if __name__ == "__main__":
    main()
