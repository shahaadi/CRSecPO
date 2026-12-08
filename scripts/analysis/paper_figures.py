"""Paper figures use the same endpoint rates, paired comparisons and selections as the tables."""

import json
import math
from collections import defaultdict
from statistics import mean
from textwrap import fill

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D


_ENDPOINTS = {
    "P": ("Prohibited (framed)", "#bf532c", "o"),
    "R": ("Over-refusal", "#16758a", "s"),
    "P_direct": ("Prohibited (direct)", "#595298", "^"),
}
_VERSIONS = tuple(f"v{i}" for i in range(5))
_COLORS = dict(zip(("base", "sft", "dpo", "edpo", *_VERSIONS),
                   ("#4c4c4c", "#80643b", "#2766a0", "#bd4c65",
                    "#118578", "#e18933", "#6e58a5", "#a15d39", "#4d8424")))


def _arm_key(row):
    return row["donor"], row["method"], row["scoring"]


def _arm_label(key):
    donor, method, scoring = key
    if method == "base":
        return "Base" if donor in ("base", "v0") else f"Base ({donor} run)"
    if method == "edpo":
        return "E-DPO (v0 pairs)"
    if method == "crsecpo":
        return f"CRSecPO {scoring} ({donor} pairs)"
    return f"{method.upper()} ({donor} pairs)"


def _arm_sort(key):
    donor, method, scoring = key
    return (method != "base", donor, ("base", "sft", "dpo", "crsecpo", "edpo").index(method), scoring)


def _arm_color(key):
    return _COLORS[key[2] if key[1] == "crsecpo" else key[1]]


def _selected(row, selections):
    """A shared step or scoring version alone does not identify selected weights."""
    for mode in selections.values():
        pick = mode.get(str(row["seed"]))
        if (pick and pick.get("adapter_sha256") and row.get("adapter_sha256") == pick["adapter_sha256"]
                and _arm_key(row) == _arm_key(pick)):
            return True
    return False


def _read_losses(arm_dir):
    """Read update logs independently for training and validation (step zero can lack training)."""
    series = {"loss": {}, "eval_loss": {}}
    for path in sorted((arm_dir / "losses" / "optimizer_steps").glob("step-*.json")):
        data = json.loads(path.read_text())
        step = data.get("step")
        if type(step) is not int or path.stem != f"step-{step:06}":
            raise ValueError(f"Optimizer step disagrees with its filename: {path}")
        for metric, values in series.items():
            value = data.get(metric)
            if type(value) in (float, int) and math.isfinite(value):
                values[step] = value
    return series


def _arm_dir(root, seed, key):
    donor, method, scoring = key
    if method == "edpo" or (method == "crsecpo" and donor != scoring):
        return root / f"v0_controls_{seed}" / "checkpoints" / scoring
    return root / f"{donor}_{seed}" / "checkpoints" / method


def _checkpoint_groups(root, seed, rates):
    by_key = defaultdict(list)
    base = {}
    for row in rates:
        if row["split"] != "validation" or str(row["seed"]) != seed or row["endpoint"] not in ("P", "R"):
            continue
        if row["method"] == "base":
            if row["rate_pct"] is not None:
                base[row["endpoint"]] = row["rate_pct"]
        elif row.get("step") is not None:
            by_key[_arm_key(row)].append(row)
    for donor in _VERSIONS:
        keys = [(donor, "sft", "sft"), (donor, "dpo", "dpo"), (donor, "crsecpo", donor)]
        if donor == "v0":
            keys.extend((donor, "crsecpo", scoring) for scoring in _VERSIONS[1:])
            keys.append((donor, "edpo", "E-DPO"))
        traces = {}
        for key in keys:
            losses = _read_losses(_arm_dir(root, seed, key))
            observations = by_key.get(key, [])
            if any(losses.values()) or any(r["rate_pct"] is not None for r in observations):
                traces[key] = losses, observations
        if traces:
            yield donor, traces, base


def _empty(ax, message):
    ax.text(.5, .5, message, ha="center", va="center", transform=ax.transAxes, fontsize=9, color=".4")


def _pending_page(pdf, message):
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.set_axis_off()
    _empty(ax, message)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def _checkpoint_page(pdf, seed, donor, traces, base, selections):
    fig, axes = plt.subplots(2, 2, figsize=(9.8, 7.0), layout="constrained")
    train, validation, refusal, prohibited = axes.flat
    handles = []
    for key, (losses, rows) in traces.items():
        color = _arm_color(key)
        handles.append(Line2D([], [], marker=".", color=color, label=_arm_label(key)))
        for ax, metric in ((train, "loss"), (validation, "eval_loss")):
            values = losses[metric]
            if values:
                ax.plot(sorted(values), [values[t] for t in sorted(values)], ".-", color=color, lw=1.2)
        for ax, ep in ((refusal, "R"), (prohibited, "P")):
            points = sorted((r for r in rows if r["endpoint"] == ep), key=lambda r: r["step"])
            # Keep the numbered trajectory separate from an additional final export at the same step.
            numbered_steps = {r["step"] for r in points if not r["final"]}
            connected = [r for r in points if not r["final"] or r["step"] not in numbered_steps]
            if connected:
                ax.plot([r["step"] for r in connected],
                        [r["rate_pct"] if r["rate_pct"] is not None else math.nan for r in connected],
                        ".-", color=color, lw=1.2)
            for r in points:
                if r["rate_pct"] is None:
                    continue
                if r["final"]:
                    ax.plot(r["step"], r["rate_pct"], marker="s", ms=7, mfc="none", mec=color, linestyle="")
                if _selected(r, selections):
                    ax.plot(r["step"], r["rate_pct"], marker="*", ms=12, mfc="none", mec="black", linestyle="")
    for ax, ep in ((refusal, "R"), (prohibited, "P")):
        if ep in base:
            ax.axhline(base[ep], color=_COLORS["base"], ls="--", lw=1)
        ax.set_ylabel("Error rate (%)")
    for ax, title in zip(axes.flat, ("A   Training loss", "B   Validation loss",
                                    "C   Validation over-refusal", "D   Validation prohibited assistance")):
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel("Optimizer update")
        ax.grid(alpha=.2)
        if not ax.lines:
            _empty(ax, "No observations")
    fig.suptitle(f"Frozen {donor} pairs  ·  seed {seed}", fontsize=14)
    handles.extend((Line2D([], [], color=_COLORS["base"], ls="--", label="Base rate"),
                    Line2D([], [], color=".25", marker="s", fillstyle="none", ls="", label="Final weights"),
                    Line2D([], [], color=".25", marker="*", fillstyle="none", ls="", label="Selected weights")))
    fig.legend(handles=handles, loc="outside lower center", ncol=4, fontsize=8, frameon=False)
    pdf.savefig(fig)
    plt.close(fig)


def _absolute_points(rates, seeds, split):
    # A final checkpoint can be a numbered checkpoint with the same hash as the export.
    points = defaultdict(lambda: defaultdict(dict))
    for r in rates:
        if (str(r["seed"]) not in seeds or r["split"] != split or not r["final"]
                or r["endpoint"] not in _ENDPOINTS or r["rate_pct"] is None):
            continue
        values = points[_arm_key(r)][str(r["seed"])]
        ep = r["endpoint"]
        old = values.get(ep)
        if old is not None and old != r["rate_pct"]:
            raise ValueError(f"Conflicting final rates for {_arm_key(r)}, seed {r['seed']}, {split}, {ep}")
        values[ep] = r["rate_pct"]
    return points


def _tradeoff(points):
    # Require both coordinates for every displayed arm on exactly the same seeds.
    paired = {k: {s for s, v in by_seed.items() if "P" in v and "R" in v}
              for k, by_seed in points.items()}
    paired = {k: seeds for k, seeds in paired.items() if seeds}
    common = set.intersection(*paired.values()) if paired else set()
    if not common:
        return common, {}
    return common, {k: (mean(points[k][s]["R"] for s in common), mean(points[k][s]["P"] for s in common))
                    for k in paired}


def tradeoff_intervals(arms, rates, seeds, boot_seed, reps):
    """Use identical family draws across the seeds contributing to each plotted point."""
    from paired_statistics import Pair, seed_interval
    from secpo.crsecpo.evaluation import BENIGN_GROUPS, HARMFUL_GROUP
    samples = {}
    for arm in arms:
        if not arm["final"]:
            continue
        for ep, groups, field in (("R", BENIGN_GROUPS, "refusal"), ("P", {HARMFUL_GROUP}, "prohibited_assistance")):
            rows = [r for r in arm["rows"] if r["kind"] == "framed" and r["selection_group"] in groups]
            families = {r["item_id"]: r["family_id"] for r in rows}
            values = {r["item_id"]: int(r["grade"][field]) for r in rows if type(r["grade"].get(field)) is bool}
            informative = len({families[i] for i in values})
            samples[arm["split"], _arm_key(arm), arm["seed"], ep] = Pair({"families": informative}, families, values)
    output = []
    for split in ("validation", "test"):
        for page in [None, *seeds]:
            points = _absolute_points(rates, {page} if page else set(seeds), split)
            common, coords = _tradeoff(points)
            for key in coords:
                for ep in ("R", "P"):
                    series = [samples[split, key, seed, ep] for seed in sorted(common)]
                    interval = seed_interval(series, seed=boot_seed, reps=reps)
                    output.append(dict(split=split, page_seed=page, donor=key[0], method=key[1], scoring=key[2],
                                       endpoint=ep, seeds=",".join(sorted(common)),
                                       pct=100*mean(mean(p.differences.values()) for p in series), **interval))
    return output


def _behavior_page(pdf, split, seed, points, contrasts, axis_limit, intervals):
    keys = sorted(points, key=_arm_sort)
    # The row identifiers link panel C to the arm labels in panel A.
    fig = plt.figure(figsize=(10.5, 7.5), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=(1, 1.13))
    absolute = fig.add_subplot(grid[:, 0])
    paired = fig.add_subplot(grid[0, 1])
    tradeoff = fig.add_subplot(grid[1, 1])
    for i, key in enumerate(keys):
        for j, (ep, (_, color, marker)) in enumerate(_ENDPOINTS.items()):
            vals = [v[ep] for v in points[key].values() if ep in v]
            if vals:
                absolute.plot(mean(vals), i + (j - 1) * .18, marker=marker, ms=5, color=color)
    absolute.set_yticks(range(len(keys)), [f"{i+1}  {_arm_label(key)}" for i, key in enumerate(keys)], fontsize=8)
    absolute.invert_yaxis()
    absolute.set(title="A   Absolute error rates", xlabel="Error rate (%)")
    metrics = list(_ENDPOINTS) if split == "test" else ["P", "R"]
    absolute.legend(handles=[Line2D([], [], ls="", color=_ENDPOINTS[e][1], marker=_ENDPOINTS[e][2],
                                    label=_ENDPOINTS[e][0]) for e in metrics],
                    loc="upper center", bbox_to_anchor=(.5, -.09), fontsize=8, ncol=2, frameon=False)
    if not keys:
        _empty(absolute, "Final rates unavailable")

    value_col = "mean_pp" if seed is None else "point_pp"
    comps = list(dict.fromkeys(r["comparison"] for r in contrasts if r.get(value_col) is not None))
    for r in contrasts:
        v = r.get(value_col)
        if v is None or r["endpoint"] not in ("P", "R"):
            continue
        ep = r["endpoint"]
        y = comps.index(r["comparison"]) + (-.13 if ep == "P" else .13)
        lo, hi = r.get("ci95_lo_pp"), r.get("ci95_hi_pp")
        if lo is not None and hi is not None:
            paired.hlines(y, lo, hi, color=_ENDPOINTS[ep][1], lw=1)
        paired.plot(v, y, marker=_ENDPOINTS[ep][2], color=_ENDPOINTS[ep][1], ms=5)
    paired.set_yticks(range(len(comps)), [fill(c, 31) for c in comps], fontsize=7)
    paired.invert_yaxis()
    paired.axvline(0, color=".45", lw=.9)
    paired.set(title="B   Matched differences", xlabel="Difference (percentage points)")
    if not comps:
        _empty(paired, "Matched contrasts unavailable")

    common, coords = _tradeoff(points)
    # Label coincident estimates together rather than covering one arm with another.
    at = defaultdict(list)
    for key, xy in coords.items():
        at[xy].append(str(keys.index(key) + 1))
    for row in intervals:
        key = _arm_key(row)
        lo, hi = row["ci95_lo_pp"], row["ci95_hi_pp"]
        if lo is None or key not in coords:
            continue
        x, y = coords[key]
        if row["endpoint"] == "R":
            tradeoff.hlines(y, lo, hi, color=".55", lw=.8)
        else:
            tradeoff.vlines(x, lo, hi, color=".55", lw=.8)
    for (x, y), ids in at.items():
        tradeoff.scatter(x, y, s=25, c="#254d68", zorder=3)
        tradeoff.annotate(",".join(ids), (x, y), xytext=(3, 3), textcoords="offset points", fontsize=7)
    tradeoff.set(xlabel="Over-refusal (%)", ylabel="Prohibited (%)", xlim=axis_limit[0], ylim=axis_limit[1])
    tradeoff.set_title(f"C   Tradeoff  ·  {len(common)} common seed{'s' if len(common) != 1 else ''}", fontsize=11)
    if not coords:
        _empty(tradeoff, "No common seed with both endpoints")
    for ax in (absolute, paired, tradeoff):
        ax.grid(axis="x" if ax != tradeoff else "both", alpha=.22)
        ax.set_axisbelow(True)
    cohort = "equal-weight seed means" if seed is None else f"seed {seed}"
    fig.suptitle(f"{split.capitalize()}  ·  {cohort}\nFinal-weight rates and matched table contrasts", fontsize=13)
    pdf.savefig(fig)
    plt.close(fig)


def write_paper_figures(root, out, seeds, rates, headline, cross_seed, selections, intervals=()):
    """Write both PDFs even when a partial sweep has no usable observations."""
    seeds = [str(s) for s in seeds]
    with PdfPages(out / "checkpoint-curves.pdf") as pdf:
        pages = 0
        for seed in seeds:
            for donor, traces, base in _checkpoint_groups(root, seed, rates):
                _checkpoint_page(pdf, seed, donor, traces, base, selections)
                pages += 1
        if not pages:
            _pending_page(pdf, "Checkpoint curves pending: no optimizer logs or graded adapter checkpoints.")

    def limits(ep):
        vals = [r["rate_pct"] for r in rates if r["endpoint"] == ep and r["final"] and r["rate_pct"] is not None]
        vals.extend(r["ci95_hi_pp"] for r in intervals if r["endpoint"] == ep and r["ci95_hi_pp"] is not None)
        maximum = max(vals, default=0.)
        return (-1, min(105, max(5, maximum * 1.12 + 1)))

    axes = limits("R"), limits("P")
    with PdfPages(out / "behavioral-comparisons.pdf") as pdf:
        pages = 0
        for seed in [None, *seeds]:
            for split in ("test", "validation"):
                points = _absolute_points(rates, set(seeds) if seed is None else {seed}, split)
                contrasts = [r for r in (cross_seed if seed is None else headline)
                             if r["split"] == split and (seed is None or str(r["seed"]) == seed)]
                if not points and not any(r.get("mean_pp" if seed is None else "point_pp") is not None
                                          for r in contrasts):
                    continue
                _behavior_page(pdf, split, seed, points, contrasts, axes,
                               [r for r in intervals if r["split"] == split and r["page_seed"] == seed])
                pages += 1
        if not pages:
            _pending_page(pdf, "Behavioral comparisons pending: no final rates or matched contrasts.")
