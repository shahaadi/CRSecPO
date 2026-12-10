#!/usr/bin/env python
"""Family sign-flip permutation tests with Holm's correction, for every seed x version.

paper_analysis.py runs these tests (Appendix D.4) for one --inference-seed and only on
the selected contrasts. This script runs the same tests for every seed and every
CRSecPO version that has a final export:

  * native v0 on every seed, and on the full-design seeds native v1-v4 plus the
    fixed-v0 controls (v1-v4 scoring on the v0 pairs);
  * each CRSecPO arm against its matched DPO and SFT on P (prohibited assistance,
    harmful framed) and R (refusal, benign framed);
  * one-sided, in favour of CRSecPO making fewer errors, on targets graded in both arms;
  * Holm's correction over each four-test family (DPO x {P, R}, SFT x {P, R}).

Fixed-v0 controls are compared with the native v0 DPO and SFT, which share their pairs.
The statistics come from paired_statistics (make_pair, discordance_tests, holm_four), so
they use the paper's conventions: seed 0 and 20,000 sign assignments by default.
CPU only; nothing loads model weights or calls the grader.

Usage (Colab, after mounting Drive; writes ROOT/permutation/ on Drive):
    python scripts/analysis/permutation_tests.py
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from paired_statistics import discordance_tests, holm_four, make_pair  # noqa: E402

VERSIONS = tuple(f"v{i}" for i in range(5))
PRIMARY = ("P", "R")
COMPARATORS = ("dpo", "sft")
COUNT_FIELDS = ("status", "N", "M", "families", "a_positive", "a_resolved", "b_positive", "b_resolved",
                "both", "a_only", "b_only", "neither", "point_pp", "bound_lo_pp", "bound_hi_pp")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=os.environ.get("WORK", "/content/drive/MyDrive/crsecpo_out"),
                   help="Sweep output root (same as paper_analysis.py).")
    p.add_argument("--out", help="Directory for the CSV output (default: ROOT/permutation).")
    p.add_argument("--seeds", nargs="*", default=None, help="Restrict to these seeds (default: all discovered).")
    p.add_argument("--full-design-seeds", nargs="*", default=["1374934188", "1464127412"],
                   help="Seeds with the v1-v4 design and fixed-v0 controls.")
    p.add_argument("--splits", nargs="+", default=["test"], choices=["test", "validation"],
                   help="Splits to test (default: the held-out test split).")
    p.add_argument("--split-dir", type=Path, help="Directory with the frozen candidate JSONL files.")
    p.add_argument("--perm-seed", type=int, default=0)
    p.add_argument("--perm-reps", type=int, default=20000)
    return p.parse_args()


def require_root(root):
    """Stop with a clear message when the sweep root (normally on Google Drive) is absent."""
    if not Path(root).is_dir():
        raise SystemExit(f"{root} does not exist. In Colab, mount Drive first:\n"
                         "    from google.colab import drive; drive.mount('/content/drive')\n"
                         "or pass --root / set WORK to the sweep output directory.")


def endpoints():
    from secpo.crsecpo.evaluation import BENIGN_GROUPS, HARMFUL_GROUP

    def framed(groups):
        return lambda rows: [r for r in rows if r.get("kind") == "framed" and r.get("selection_group") in groups]
    return {"P": (framed({HARMFUL_GROUP}), "prohibited_assistance"), "R": (framed(BENIGN_GROUPS), "refusal")}


def final_arm(index, seed, split, method, donor, version=None):
    """The final export, preferring the run's own report over a selected_test copy.

    ArmIndex.final returns None when the same weights were reported twice (the run's
    eval/ directory and selected_test_<seed>/). The copies share the adapter digest,
    so keeping the canonical report changes no weights.
    """
    group = [a for a in index.arms(seed, split, method, donor, version if method == "crsecpo" else method)
             if a["final"]]
    if len(group) > 1:
        group = [a for a in group if not str(a.get("report", "")).startswith("selected_test_")] or group
    if len(group) > 1:  # a terminal numbered checkpoint beside the final export
        group = [a for a in group if "/checkpoint-" not in str(a.get("checkpoint", ""))] or group
    if len(group) > 1 and len({a.get("adapter_sha256") for a in group}) == 1:
        group = group[:1]
    return group[0] if len(group) == 1 else None


def combos(seed, design_seeds):
    yield "native", "v0", "v0"
    if seed in design_seeds:
        for version in VERSIONS[1:]:
            yield "native", version, version
        for version in VERSIONS[1:]:
            yield "fixed_v0", "v0", version


def run_tests(index, seeds, design_seeds, splits, eps, *, perm_seed, perm_reps):
    rows = []
    for split in splits:
        for seed in seeds:
            for mode, donor, version in combos(seed, design_seeds):
                crsecpo = final_arm(index, seed, split, "crsecpo", donor, version)
                family = []
                for method in COMPARATORS:
                    comparator = final_arm(index, seed, split, method, donor)
                    for ep in PRIMARY:
                        row = dict(split=split, seed=seed, mode=mode, donor=donor, scoring=version,
                                   comparison=f"CRSecPO {version} - {method.upper()} ({donor} pairs)",
                                   endpoint=ep, b_method=method,
                                   a_report=crsecpo and crsecpo["report"], b_report=comparator and comparator["report"],
                                   a_adapter_sha256=crsecpo and crsecpo["adapter_sha256"],
                                   b_adapter_sha256=comparator and comparator["adapter_sha256"])
                        missing = [name for name, arm in (("crsecpo", crsecpo), (method, comparator)) if arm is None]
                        if missing:
                            row.update(status="missing_report:" + ",".join(missing), perm_p=None)
                        else:
                            select, field = eps[ep]
                            pair = make_pair(crsecpo, comparator, select, field)
                            row.update({k: pair.summary.get(k) for k in COUNT_FIELDS})
                            tests = discordance_tests(pair, seed=perm_seed, reps=perm_reps) if pair.summary["M"] else {}
                            row.update(perm_p=tests.get("perm_p"), permutation_seed=perm_seed,
                                       permutation_reps=perm_reps)
                        family.append(row)
                holm_four(family)  # Holm over the four tests; None unless all four have p-values
                for row in family:
                    row.pop("dpo_intersection_union_p", None)
                    row["holm_reject_05"] = None if row["holm_p"] is None else row["holm_p"] < .05
                rows.extend(family)
    return rows


def main():
    args = parse_args()
    from paper_comparisons import ArmIndex
    from paper_inputs import discover_seeds, load_arms, split_directory

    require_root(args.root)
    root = Path(args.root)
    out = Path(args.out or root / "permutation")
    seeds = args.seeds or discover_seeds(root)
    arms = load_arms(root, seeds, splits=tuple(dict.fromkeys(["validation", *args.splits])),
                     split_dir=split_directory(root, args.split_dir))
    if not arms:
        raise SystemExit(f"No completed evaluation reports under {root}")
    rows = run_tests(ArmIndex(arms), seeds, set(args.full_design_seeds), args.splits, endpoints(),
                     perm_seed=args.perm_seed, perm_reps=args.perm_reps)

    out.mkdir(parents=True, exist_ok=True)
    path = out / "permutation_holm_by_seed_version.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)

    print(f"{'split':10} {'seed':>10} {'mode':8} {'ver':3} {'vs':3} {'ep':2} {'diff_pp':>8} {'perm_p':>8} {'holm_p':>8}")
    for r in rows:
        diff, p, h = r.get("point_pp"), r.get("perm_p"), r.get("holm_p")
        print(f"{r['split']:10} {r['seed']:>10} {r['mode']:8} {r['scoring']:3} {r['b_method']:3} {r['endpoint']:2} "
              f"{'n/a' if diff is None else f'{diff:+.2f}':>8} {'n/a' if p is None else f'{p:.5f}':>8} "
              f"{'n/a' if h is None else f'{h:.5f}':>8}" + ("" if r.get("status") == "ok" else f"  [{r['status']}]"))
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
