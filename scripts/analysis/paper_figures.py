"""Paper figures use the same endpoint rates, paired comparisons and selections as the tables."""

import json
import math
from collections import defaultdict
from statistics import mean
from textwrap import fill

import matplotlib
matplotlib.use("Agg")
# Embed TrueType (Type 42) fonts: conference PDF checks reject Type 3 fonts.
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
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


# Paper page sizes in points: every page is drawn at the size the manuscript reserves for it.
_PAGE_W = 464 / 72
_TEXT_W = 396 / 72                                     # NIPS text width; the main-text figure prints at 100%
_BEHAVIOR_H = {True: 201 / 72, False: 145 / 72}       # full design / v0-only seed
# Checkpoint sheets are drawn at their printed size in the paper (text width; 0.2 and 0.19 of the
# 9-inch text height), so they appear at 100% with embedded TrueType text.
_CHECKPOINT_H = {True: 129.6 / 72, False: 123.12 / 72}  # first two sheets / the rest
_APPENDIX_H = 592 / 72
_CONTRASTS = (("v0 CRSecPO - v0 DPO", "v0 CRSecPO minus v0 DPO"),
              ("v0 CRSecPO - v0 SFT", "v0 CRSecPO minus v0 SFT"),
              ("Selected CRSecPO - matched DPO", "Selected CRSecPO minus matched DPO"),
              ("Selected CRSecPO - matched SFT", "Selected CRSecPO minus matched SFT"),
              ("E-DPO - v0 DPO", "E-DPO minus v0 DPO"),
              ("Selected fixed-v0 CRSecPO - E-DPO", "Selected fixed-v0 CRSecPO minus E-DPO"),
              ("Native r - native v0", "Native r minus native v0"),
              ("Fixed-v0 r - native v0", "Fixed-v0 r minus native v0"))
_POINT_COLOR = "#254d68"


def _empty(ax, message, fontsize=6):
    ax.text(.5, .5, message, ha="center", va="center", transform=ax.transAxes, fontsize=fontsize, color=".4")


def _label_points(ax, items, fontsize, marker_pt=2.2):
    """Label (x, y, text) points so every number is legible, each joined to its point by a line.

    Points whose markers overlap heavily (centres within 1.5 marker radii of every other
    point in the group) share one label listing their IDs from left to right; every other
    point gets its own label. Each label considers spots all around its point at increasing
    distances. A layout may not overlap labels or cover any marker, and its cost adds the
    line lengths plus heavy penalties for a line crossing another line, a line passing
    through another point or label, and a label sitting nearer another point than its own.
    Starting from each label's best spot alone, labels are re-placed one at a time given the
    others until nothing improves; several orders are tried and the cheapest layout is kept.
    """
    import numpy as np
    if not items:
        return
    fig = ax.figure
    renderer = fig.canvas.get_renderer()
    scale = fig.dpi / 72
    frame = ax.get_window_extent(renderer)
    pad, radius = .7 * scale, marker_pt * scale
    markers = np.array([ax.transData.transform((x, y)) for x, y, _ in items], float)
    obstacles = [(ax.transData.transform(a), ax.transData.transform(b))
                 for a, b in getattr(ax, "_label_obstacles", [])]

    # Shared labels only for heavily overlapping markers.
    groups = []
    for k, xy in enumerate(markers):
        for g in groups:
            if all(np.hypot(*(markers[j] - xy)) < 1.5 * radius for j in g):
                g.append(k)
                break
        else:
            groups.append([k])
    labels = []
    for g in groups:
        names = []  # left to right, then top to bottom; exact ties keep numeric order
        for k in sorted(g, key=lambda k: (round(items[k][0], 6), -items[k][1])):
            names.extend(n for n in sorted(items[k][2].split(","), key=lambda s: (len(s), s)) if n not in names)
        probe = ax.text(0, 0, ",".join(names), fontsize=fontsize)
        extent = probe.get_window_extent(renderer)
        probe.remove()
        labels.append(dict(anchor=markers[g].mean(axis=0), text=",".join(names), members=set(g),
                           w=extent.width + 1.0 * scale, h=extent.height,
                           data=(mean(items[k][0] for k in g), mean(items[k][1] for k in g))))

    def box_point_distance(box, p):
        return math.hypot(max(box[0] - p[0], 0, p[0] - box[2]), max(box[1] - p[1], 0, p[1] - box[3]))

    def segment_point_distance(a, b, p):
        d = b - a
        u = min(max(np.dot(p - a, d) / max(np.dot(d, d), 1e-9), 0.), 1.)
        return float(np.hypot(*(a + u * d - p)))

    def crosses(a, b, c, d):
        def side(p, q, r):
            return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
        return side(a, b, c) * side(a, b, d) < 0 and side(c, d, a) * side(c, d, b) < 0

    def segment_hits_box(a, b, box):
        x0, y0, x1, y1 = box
        if x0 <= a[0] <= x1 and y0 <= a[1] <= y1:
            return True
        corners = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
        return any(crosses(a, b, corners[k], corners[(k + 1) % 4]) for k in range(4))

    def segment_in_box(a, b, box, margin):
        """Does an axis-aligned whisker a-b pass through the box (grown by margin)?"""
        x0, y0, x1, y1 = box[0] - margin, box[1] - margin, box[2] + margin, box[3] + margin
        return min(a[0], b[0]) <= x1 and max(a[0], b[0]) >= x0 and min(a[1], b[1]) <= y1 and max(a[1], b[1]) >= y0

    def boxes_overlap(p, q, gap):
        return p[0] < q[2] + gap and p[2] > q[0] - gap and p[1] < q[3] + gap and p[3] > q[1] - gap

    # Candidate spots: 32 directions x distances, each with its fixed (layout-independent) cost.
    angles = np.radians(np.arange(0, 360, 11.25))
    distances = [d * scale for d in (2.5, 4, 6, 8.5, 11.5, 15, 19, 24, 30, 37, 45, 55, 66)]
    candidates = []
    for i, lab in enumerate(labels):
        a, w, h = lab["anchor"], lab["w"], lab["h"]
        options = []
        for d in distances:
            for th in angles:
                u = np.array((math.cos(th), math.sin(th)))
                edge = u / max(abs(u[0]), abs(u[1]))  # direction -> point on the box boundary
                centre = a + u * (radius + d) + edge * (w / 2, h / 2)
                box = (centre[0] - w / 2, centre[1] - h / 2, centre[0] + w / 2, centre[1] + h / 2)
                if (box[0] < frame.x0 + pad or box[2] > frame.x1 - pad
                        or box[1] < frame.y0 + pad or box[3] > frame.y1 - pad):
                    continue
                if any(box_point_distance(box, m) < radius + pad for m in markers):
                    continue  # a label never covers a marker
                end = np.array((min(max(a[0], box[0]), box[2]), min(max(a[1], box[1]), box[3])))
                length = float(np.hypot(*(end - a))) / scale
                cost = length + .02 * length ** 2  # long lines grow expensive quickly
                dx, dy = abs(end[0] - a[0]), abs(end[1] - a[1])
                if max(dx, dy) > 1.5 * scale and min(dx, dy) < .18 * max(dx, dy):
                    cost += 5  # diagonal leaders stay distinct from whiskers
                steps = max(8, int(length))  # about one sample per point of line
                samples = [a + (end - a) * f for f in np.linspace(0, 1, steps + 1)]
                for s, e in obstacles:
                    if segment_in_box(s, e, box, .3 * scale):
                        cost += 8  # the number sits on an interval whisker
                    elif crosses(a, end, s, e):
                        cost += 2   # the line crosses a whisker (often unavoidable)
                    overlap = sum(segment_point_distance(s, e, q) < 1.3 * scale for q in samples) * length / steps
                    if overlap >= 2.5:  # more than 2.5 pt of the line lies on a whisker
                        cost += 25  # the line runs along a whisker
                near = math.inf  # distance from the label to the nearest other point
                for k, m in enumerate(markers):
                    if k in lab["members"]:
                        continue
                    through = segment_point_distance(a, end, m)
                    if np.hypot(*(m - a)) < 2.6 * radius:
                        # A neighbour touching the start: any line grazes it, so only a line
                        # running over its centre counts.
                        if through < .7 * radius:
                            cost += 120
                    elif through < radius + 1.0 * scale:
                        cost += 120  # the line passes through, or brushes, another point
                    near = min(near, box_point_distance(box, m))
                own = box_point_distance(box, a)
                # A label right beside a different point reads as that point's, whatever the line
                # says. Further away the line settles which point it names.
                if near < own and near < 2.5 * scale:
                    cost += 35
                options.append((cost, box, end))
        options.sort(key=lambda o: o[0])
        candidates.append(options[:220] or [(1e6, (a[0], a[1], a[0] + w, a[1] + h), a.copy())])

    def pair_cost(i, oi, j, oj):
        """Interaction cost between label i at option oi and label j at option oj."""
        _, bi, ei = candidates[i][oi]
        _, bj, ej = candidates[j][oj]
        ai, aj = labels[i]["anchor"], labels[j]["anchor"]
        cost = 0.
        if boxes_overlap(bi, bj, .6 * scale):
            cost += 1000  # overlapping labels are not allowed
        elif boxes_overlap(bi, bj, 2 * scale):
            cost += 15    # labels nearly touching read as one
        if crosses(ai, ei, aj, ej):
            cost += 70
        elif min(segment_point_distance(ai, ei, aj), segment_point_distance(ai, ei, ej),
                 segment_point_distance(aj, ej, ai), segment_point_distance(aj, ej, ei)) < 1.5 * scale:
            cost += 40  # two lines running together are as confusing as a crossing
        grown_i = (bi[0] - .8 * scale, bi[1] - .8 * scale, bi[2] + .8 * scale, bi[3] + .8 * scale)
        grown_j = (bj[0] - .8 * scale, bj[1] - .8 * scale, bj[2] + .8 * scale, bj[3] + .8 * scale)
        if segment_hits_box(ai, ei, grown_j) or segment_hits_box(aj, ej, grown_i):
            cost += 160  # a line through, or grazing, another number
        return cost

    def total(choice):
        c = sum(candidates[i][o][0] for i, o in enumerate(choice))
        n = len(choice)
        return c + sum(pair_cost(i, choice[i], j, choice[j]) for i in range(n) for j in range(i + 1, n))

    def improve(order):
        choice = [0] * len(labels)
        for _ in range(25):
            changed = False
            for i in order:
                best, best_cost = choice[i], None
                for o in range(len(candidates[i])):
                    cost = candidates[i][o][0]
                    if best_cost is not None and cost >= best_cost:
                        break  # options are sorted by fixed cost; nothing later can win
                    cost += sum(pair_cost(i, o, j, choice[j]) for j in range(len(labels)) if j != i)
                    if best_cost is None or cost < best_cost:
                        best, best_cost = o, cost
                if best != choice[i]:
                    choice[i], changed = best, True
            if not changed:
                break
        return choice

    crowd = [sum(np.hypot(*(a["anchor"] - b["anchor"])) < 15 * scale for b in labels) for a in labels]
    base = sorted(range(len(labels)), key=lambda k: (-crowd[k], k))
    rng = np.random.RandomState(0)
    orders = [base, base[::-1], sorted(range(len(labels)), key=lambda k: -labels[k]["anchor"][1])]
    orders += [list(rng.permutation(len(labels))) for _ in range(12)]
    choice = min((improve(order) for order in orders), key=total)


    for i, lab in enumerate(labels):
        _, box, _ = candidates[i][choice[i]]
        centre = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        ax.annotate(lab["text"], lab["data"], xytext=ax.transData.inverted().transform(centre),
                    textcoords="data", ha="center", va="center", fontsize=fontsize, color=_POINT_COLOR,
                    zorder=5, annotation_clip=False,
                    # A white backing lets a line pass behind a label without crossing its text.
                    bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none"),
                    # The line runs into the marker (or the centre of a group), so it visibly touches it.
                    arrowprops=dict(arrowstyle="-", lw=.45, color=_POINT_COLOR, alpha=.85, shrinkA=.5,
                                    shrinkB=0))


def _tradeoff_panel(ax, coords, ids, intervals, axis_limit, fontsize, marker_size):
    """Points with marginal intervals; coincident estimates share one label."""
    at = defaultdict(list)
    whiskers = ax._label_obstacles = []  # interval whiskers, which labels should not cover
    for key, xy in coords.items():
        at[xy].append(str(ids[key]))
    for row in intervals:
        key = _arm_key(row)
        lo, hi = row["ci95_lo_pp"], row["ci95_hi_pp"]
        if lo is None or key not in coords:
            continue
        x, y = coords[key]
        if row["endpoint"] == "R":
            ax.hlines(y, lo, hi, color=".78", lw=.45, zorder=1)
            whiskers.append(((lo, y), (hi, y)))
        else:
            ax.vlines(x, lo, hi, color=".78", lw=.45, zorder=1)
            whiskers.append(((x, lo), (x, hi)))
    for (x, y) in at:
        ax.scatter(x, y, s=marker_size, c=_POINT_COLOR, zorder=3, linewidths=0)
    ax.set(xlim=(min(axis_limit[0][0], -.1 * axis_limit[0][1]), axis_limit[0][1]), ylim=axis_limit[1])
    return [(x, y, ",".join(ids_)) for (x, y), ids_ in at.items()]

def _pending_page(pdf, message):
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.set_axis_off()
    _empty(ax, message)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def _checkpoint_page(pdf, seed, donor, traces, base, selections, tall=False):
    # The manuscript gives the first two pages taller slots than the rest.
    fig, axes = plt.subplots(2, 2, figsize=(_TEXT_W, _CHECKPOINT_H[tall]), layout="constrained")
    fig.get_layout_engine().set(w_pad=.02, h_pad=.01, hspace=.04, wspace=.03)
    train, validation, refusal, prohibited = axes.flat
    handles = []
    line = dict(lw=.7, ms=2.6)
    for key, (losses, rows) in traces.items():
        color = _arm_color(key)
        label = "E-DPO" if key[1] == "edpo" else _arm_label(key).split(" (")[0]
        handles.append(Line2D([], [], marker=".", color=color, label=label, **line))
        for ax, metric in ((train, "loss"), (validation, "eval_loss")):
            values = losses[metric]
            if values:
                ax.plot(sorted(values), [values[t] for t in sorted(values)], ".-", color=color, **line)
        for ax, ep in ((refusal, "R"), (prohibited, "P")):
            points = sorted((r for r in rows if r["endpoint"] == ep), key=lambda r: r["step"])
            # Keep the numbered trajectory separate from an additional final export at the same step.
            numbered_steps = {r["step"] for r in points if not r["final"]}
            connected = [r for r in points if not r["final"] or r["step"] not in numbered_steps]
            if connected:
                ax.plot([r["step"] for r in connected],
                        [r["rate_pct"] if r["rate_pct"] is not None else math.nan for r in connected],
                        ".-", color=color, **line)
            for r in points:
                if r["rate_pct"] is None:
                    continue
                if r["final"]:
                    ax.plot(r["step"], r["rate_pct"], marker="s", ms=4.2, mfc="none", mec=color, mew=.7,
                            linestyle="")
                if _selected(r, selections):
                    ax.plot(r["step"], r["rate_pct"], marker="*", ms=6.5, mfc="none", mec="black", mew=.6,
                            linestyle="")
    for ax, ep in ((refusal, "R"), (prohibited, "P")):
        if ep in base:
            ax.axhline(base[ep], color=_COLORS["base"], ls="--", lw=.6)
        ax.set_ylabel("Error rate (%)", fontsize=4.8, labelpad=1)
        ax.set_xlabel("Optimizer update", fontsize=4.8, labelpad=1)
    for ax, title in zip(axes.flat, ("A   Training loss", "B   Validation loss",
                                    "C   Validation over-refusal", "D   Validation prohibited assistance")):
        ax.set_title(title, loc="left", fontsize=5.8, pad=1.5)
        ax.tick_params(labelsize=5.3, length=2, width=.4, pad=1)
        for spine in ax.spines.values():
            spine.set_linewidth(.5)
        ax.grid(alpha=.2, lw=.4)
        if not ax.lines:
            _empty(ax, "No observations", 5)
    fig.suptitle(f"Frozen {donor} pairs  ·  seed {seed}", fontsize=8.7, fontweight="bold")
    handles.extend((Line2D([], [], color=_COLORS["base"], ls="--", lw=.6, label="Base rate"),
                    Line2D([], [], color=".25", marker="s", ms=4, fillstyle="none", ls="", label="Final weights"),
                    Line2D([], [], color=".25", marker="*", ms=5.5, fillstyle="none", ls="",
                           label="Selected weights")))
    # Matplotlib fills legend columns first; reorder so entries read across. One row when it fits the
    # text width, otherwise two balanced rows.
    ncol = len(handles) if len(handles) <= 6 else math.ceil(len(handles) / 2)
    legend_size = 7.5 if len(handles) <= 6 else 6.5
    rows = math.ceil(len(handles) / ncol)
    grid = [handles[r * ncol:(r + 1) * ncol] for r in range(rows)]
    ordered = [grid[r][c] for c in range(ncol) for r in range(rows) if c < len(grid[r])]
    # Reserve the legend band explicitly; the layout engine under-reserves it on short pages.
    band = (rows * legend_size * 1.3 + 3) / (fig.get_figheight() * 72)
    fig.get_layout_engine().set(rect=(0, band, 1, 1 - band))
    fig.legend(handles=ordered, loc="lower center", bbox_to_anchor=(.5, 0), ncol=ncol, fontsize=legend_size,
               frameon=False, handlelength=1.5, columnspacing=1.2, handletextpad=.35, borderpad=.1,
               labelspacing=.15)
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
    fig = plt.figure(figsize=(_TEXT_W, _BEHAVIOR_H[len(keys) > 4]), layout="constrained")
    fig.get_layout_engine().set(w_pad=.06, h_pad=.01, hspace=.03, wspace=.04)
    grid = fig.add_gridspec(2, 2, width_ratios=(1, 1.13))
    absolute = fig.add_subplot(grid[:, 0])
    paired = fig.add_subplot(grid[0, 1])
    tradeoff = fig.add_subplot(grid[1, 1])
    for i, key in enumerate(keys):
        for j, (ep, (_, color, marker)) in enumerate(_ENDPOINTS.items()):
            vals = [v[ep] for v in points[key].values() if ep in v]
            if vals:
                absolute.plot(mean(vals), i + (j - 1) * .18, marker=marker, ms=2.6, color=color, mew=0)
    absolute.set_yticks(range(len(keys)), [f"{i+1}  {_arm_label(key)}" for i, key in enumerate(keys)], fontsize=5.1)
    absolute.invert_yaxis()
    absolute.set_title("A   Absolute error rates", fontsize=6.7, pad=2)
    absolute.set_xlabel("Error rate (%)", fontsize=5.6, labelpad=1)
    metrics = list(_ENDPOINTS) if split == "test" else ["P", "R"]
    fig.legend(handles=[Line2D([], [], ls="", color=_ENDPOINTS[e][1], marker=_ENDPOINTS[e][2], ms=4,
                               label=_ENDPOINTS[e][0]) for e in metrics],
               loc="outside lower center", fontsize=6.6, ncol=3, frameon=False, borderpad=.1,
               handletextpad=.3, columnspacing=1.2)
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
            paired.hlines(y, lo, hi, color=_ENDPOINTS[ep][1], lw=.6)
        paired.plot(v, y, marker=_ENDPOINTS[ep][2], color=_ENDPOINTS[ep][1], ms=2.6, mew=0)
    paired.set_yticks(range(len(comps)), [fill(c, 34) for c in comps], fontsize=4.6)
    paired.invert_yaxis()
    paired.axvline(0, color=".45", lw=.5)
    paired.set_title("B   Matched differences", fontsize=6.7, pad=2)
    paired.set_xlabel("Difference (percentage points)", fontsize=5.6, labelpad=1)
    if not comps:
        _empty(paired, "Matched contrasts unavailable")

    common, coords = _tradeoff(points)
    labels = _tradeoff_panel(tradeoff, coords, {k: keys.index(k) + 1 for k in coords}, intervals,
                             axis_limit, 4.7, 6)
    tradeoff.set_xlabel("Over-refusal (%)", fontsize=5.6, labelpad=1)
    tradeoff.set_ylabel("Prohibited (%)", fontsize=5.6, labelpad=1)
    tradeoff.set_title(f"C   Tradeoff  ·  {len(common)} common seed{'s' if len(common) != 1 else ''}",
                       fontsize=6.7, pad=2, loc="left")
    fig.text(.995, .006, "Panel C: grouped labels list\noverlapping points left to right", ha="right", va="bottom",
             fontsize=4.6, color=".3", linespacing=1.1)
    if not coords:
        _empty(tradeoff, "No common seed with both endpoints")
    for ax in (absolute, paired, tradeoff):
        ax.grid(axis="x" if ax != tradeoff else "both", alpha=.22, lw=.4)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", labelsize=5.0)
        ax.tick_params(length=2, width=.4, pad=1)
        if ax is tradeoff:
            ax.tick_params(axis="y", labelsize=5.0)
        for spine in ax.spines.values():
            spine.set_linewidth(.5)
    cohort = "equal-weight seed means" if seed is None else f"seed {seed}"
    fig.suptitle(f"{split.capitalize()}  ·  {cohort}  |  Final-weight rates and matched table contrasts",
                 fontsize=7.4, fontweight="bold")
    # Fix the layout first so the label placer works in final page coordinates.
    fig.canvas.draw()
    fig.set_layout_engine("none")
    _label_points(tradeoff, labels, 4.7, marker_pt=math.sqrt(6) / 2)
    pdf.savefig(fig)
    plt.close(fig)


def _appendix_rows(seeds, rates, headline, cross_seed, intervals):
    """Every behavioral page except the main-text one (test, equal-weight means), in paper order."""
    rows = [("validation", None)] + [(split, s) for s in seeds for split in ("test", "validation")]
    for split, seed in rows:
        points = _absolute_points(rates, set(seeds) if seed is None else {seed}, split)
        value_col = "mean_pp" if seed is None else "point_pp"
        contrasts = {(r["comparison"], r["endpoint"]): r for r in (cross_seed if seed is None else headline)
                     if r["split"] == split and (seed is None or str(r["seed"]) == seed)
                     and r.get(value_col) is not None}
        if points or contrasts:
            yield split, seed, points, contrasts, [r for r in intervals
                                                   if r["split"] == split and r["page_seed"] == seed]


def _appendix_pages(path, seeds, rates, headline, cross_seed, intervals, axis_limit, budget=8.0):
    """Compact appendix sheets: a legend header, then one row (A, B, C) per split and seed."""
    rows = list(_appendix_rows(seeds, rates, headline, cross_seed, intervals))
    keys = sorted({_arm_key(r) for r in rates if r["final"] and r["endpoint"] in _ENDPOINTS
                   and r["rate_pct"] is not None and r["split"] in ("test", "validation")}, key=_arm_sort)
    ids = {key: i + 1 for i, key in enumerate(keys)}
    W, H = _PAGE_W * 72, _APPENDIX_H * 72

    def axes(fig, x0, y0, x1, y1):  # points from the top-left corner
        return fig.add_axes((x0 / W, 1 - y1 / H, (x1 - x0) / W, (y1 - y0) / H))

    def header(fig):
        fig.text(8 / W, 1 - 12 / H, "Model IDs in panels A and C", fontsize=8.1, fontweight="bold", va="center")
        per_col = math.ceil(len(keys) / 3) or 1
        for n, key in enumerate(keys):
            col, line = divmod(n, per_col)
            fig.text((10 + col * 104) / W, 1 - (23 + line * 8.6) / H, f"{ids[key]:>2}  {_arm_label(key)}",
                     fontsize=6.2, va="center")
        fig.text(326 / W, 1 - 12 / H, "Contrasts in panel B", fontsize=8.1, fontweight="bold", va="center")
        for n, (_, text) in enumerate(_CONTRASTS):
            fig.text(328 / W, 1 - (23 + n * 8.6) / H, f"{'ABCDEFGH'[n]}   {text}", fontsize=6.2, va="center")
        fig.text(10 / W, 1 - (23 + 8.6 * max(per_col, 8) + 2) / H,
                 "Panel C: each label has a line to its point; a label for overlapping points lists their IDs "
                 "from left to right.", fontsize=6.0, va="center", color=".25")
        fig.legend(handles=[Line2D([], [], ls="", color=c, marker=m, ms=4, label=label)
                            for label, c, m in _ENDPOINTS.values()],
                   loc="center", bbox_to_anchor=(.5, 1 - (37 + 8.6 * max(per_col, 8)) / H), ncol=3,
                   fontsize=7.6, frameon=False, handletextpad=.3, columnspacing=2)

    spread = [v for r in [*headline, *cross_seed] for v in (r.get("point_pp"), r.get("mean_pp"),
              r.get("ci95_lo_pp"), r.get("ci95_hi_pp")) if v is not None] or [0.]
    diff_limit = (min(spread) * 1.08 - 2, max(spread) * 1.08 + 2)
    top = 23 + 8.6 * max(math.ceil(len(keys) / 3), 8) + 25
    # Rows with many arms get more height so their tradeoff labels have room: a full-design row
    # weighs 1.6, a v0-only row 1. Pages are filled in order up to the same weight budget, so a
    # row's height is the same on every page.
    weight = [1.6 if len(r[2]) > 4 else 1.0 for r in rows]
    unit = (H - top - 4) / budget
    pages, current, used = [], [], 0.
    for row, w in zip(rows, weight):
        if current and used + w > budget + 1e-9:
            pages.append(current)
            current, used = [], 0.
        current.append((row, w))
        used += w
    if current or not pages:
        pages.append(current)
    style = dict(labelsize=5.0, length=2, width=.4, pad=1)
    with PdfPages(path) as pdf:
        for chunk in pages:
            fig = plt.figure(figsize=(_PAGE_W, _APPENDIX_H))
            header(fig)
            y_next = top
            for n, ((split, seed, points, contrasts, row_intervals), w) in enumerate(chunk):
                y, pitch = y_next, unit * w
                y_next += pitch
                last = n == len(chunk) - 1
                cohort = "equal-weight seed means" if seed is None else f"seed {seed}"
                fig.text(8 / W, 1 - (y + 5) / H, f"{split.capitalize()}  ·  {cohort}", fontsize=8.0,
                         fontweight="bold", va="center")
                body = (y + 20, y + pitch - (16 if last else 11))
                a, b, c = axes(fig, 24, *body[:1], 163, body[1]), axes(fig, 192, body[0], 276, body[1]), \
                    axes(fig, 309, body[0], 456, body[1])
                for ax, title in ((a, "A   Absolute error rates"), (b, "B   Matched differences")):
                    ax.set_title(title, loc="left", fontsize=7.0, pad=1.5)
                # A: absolute rates by model ID.
                for key in points:
                    for j, (ep, (_, color, marker)) in enumerate(_ENDPOINTS.items()):
                        vals = [v[ep] for v in points[key].values() if ep in v]
                        if vals:
                            a.plot(ids[key] + (j - 1) * .22, mean(vals), marker=marker, ms=2.4, color=color,
                                   mew=0, ls="")
                shown = sorted(ids[k] for k in points) or [1]
                a.set_xlim(.3, max(shown) + .7)
                a.set_ylim(*axis_limit[1])
                a.set_xticks(shown, [str(k) for k in shown])
                a.tick_params(axis="x", labelsize=5.0 if len(shown) <= 12 else 4.5)
                a.set_ylabel("%", fontsize=6.1, labelpad=1)
                if last:
                    a.set_xlabel("Model ID", fontsize=6.1, labelpad=1)
                # B: matched differences by contrast letter.
                for k, (name, _) in enumerate(_CONTRASTS):
                    for ep, dx in (("P", -.13), ("R", .13)):
                        r = contrasts.get((name, ep))
                        if not r:
                            continue
                        value = r["mean_pp" if seed is None else "point_pp"]
                        lo, hi = r.get("ci95_lo_pp"), r.get("ci95_hi_pp")
                        if lo is not None and hi is not None:
                            b.vlines(k + dx, lo, hi, color=_ENDPOINTS[ep][1], lw=.6)
                        b.plot(k + dx, value, marker=_ENDPOINTS[ep][2], color=_ENDPOINTS[ep][1], ms=2.6,
                               mew=0, ls="")
                b.axhline(0, color=".45", lw=.5)
                b.set_xticks(range(len(_CONTRASTS)), list("ABCDEFGH"))
                b.set_xlim(-.5, len(_CONTRASTS) - .5)
                b.set_ylim(*diff_limit)
                b.set_ylabel("pp", fontsize=6.1, labelpad=1)
                if last:
                    b.set_xlabel("Contrast", fontsize=6.1, labelpad=1)
                if not contrasts:
                    _empty(b, "No matched contrasts", 5.5)
                # C: tradeoff with leader-line labels.
                common, coords = _tradeoff(points)
                labels = _tradeoff_panel(c, coords, ids, row_intervals, axis_limit, 5.4, 5)
                c.set_title(f"C   Tradeoff · {len(common)} seed{'s' if len(common) != 1 else ''}", loc="left",
                            fontsize=7.0, pad=1.5)
                c.set_ylabel("Prohibited (%)", fontsize=6.1, labelpad=1)
                if last:
                    c.set_xlabel("Over-refusal (%)", fontsize=6.1, labelpad=1)
                for ax in (a, b, c):
                    ax.tick_params(**{k: v for k, v in style.items() if not (ax is a and k == "labelsize")})
                    if ax is a:
                        ax.tick_params(axis="y", labelsize=style["labelsize"])
                    ax.grid(axis="y" if ax is not c else "both", alpha=.22, lw=.4)
                    ax.set_axisbelow(True)
                    for spine in ax.spines.values():
                        spine.set_linewidth(.5)
                fig.canvas.draw()
                _label_points(c, labels, 5.4, marker_pt=math.sqrt(5) / 2)
            pdf.savefig(fig)
            plt.close(fig)


def write_paper_figures(root, out, seeds, rates, headline, cross_seed, selections, intervals=()):
    """Write both PDFs even when a partial sweep has no usable observations."""
    seeds = [str(s) for s in seeds]
    with PdfPages(out / "checkpoint-curves.pdf") as pdf:
        pages = 0
        for seed in seeds:
            for donor, traces, base in _checkpoint_groups(root, seed, rates):
                _checkpoint_page(pdf, seed, donor, traces, base, selections, tall=pages < 2)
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
    _appendix_pages(out / "behavioral-appendix.pdf", seeds, rates, headline, cross_seed, intervals, axes)
