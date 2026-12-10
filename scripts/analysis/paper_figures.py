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


# Paper page sizes in points: every page is drawn at the size the manuscript reserves for it.
_PAGE_W = 464 / 72
_BEHAVIOR_H = {True: 201 / 72, False: 145 / 72}       # full design / v0-only seed
_CHECKPOINT_H = {True: 182 / 72, False: 148 / 72}     # first two pages / the rest
_APPENDIX_H = 592 / 72
_CONTRASTS = (("v0 CRSecPO - v0 DPO", "v0 CRSecPO minus v0 DPO"),
              ("v0 CRSecPO - v0 SFT", "v0 CRSecPO minus v0 SFT"),
              ("Selected CRSecPO - matched DPO", "Native winner minus matched DPO"),
              ("Selected CRSecPO - matched SFT", "Native winner minus matched SFT"),
              ("E-DPO - v0 DPO", "E-DPO minus v0 DPO"),
              ("Selected fixed-v0 CRSecPO - E-DPO", "Fixed-v0 winner minus E-DPO"),
              ("Native r - native v0", "Native r minus native v0"),
              ("Fixed-v0 r - native v0", "Fixed-v0 r minus native v0"))
_POINT_COLOR = "#254d68"


def _empty(ax, message, fontsize=6):
    ax.text(.5, .5, message, ha="center", va="center", transform=ax.transAxes, fontsize=fontsize, color=".4")


def _label_points(ax, items, fontsize, marker_pt=2.2):
    """Label (x, y, text) points so every number is legible, each joined to its point by a line.

    1. Only points whose markers overlap heavily (centres within 1.5 marker radii of every
       other point in the group) share one label, listing their IDs from left to right, with
       its line to the group. Every other point gets its own label and line.
    2. Dense clusters (four or more labels linked within 12 pt) list their labels in a column
       beside the cluster, in the same top-to-bottom order as the points, so the lines run in
       parallel and do not cross. A column too tall for the panel alternates between two.
    3. Every other label goes just beside its point, never within 3 pt of another point and
       never with a line crossing another line; failing that, the nearest such spot.
    """
    import numpy as np
    if not items:
        return
    fig = ax.figure
    renderer = fig.canvas.get_renderer()
    scale = fig.dpi / 72
    frame = ax.get_window_extent(renderer)
    pad, radius = .7 * scale, marker_pt * scale
    markers = [np.asarray(ax.transData.transform((x, y)), float) for x, y, _ in items]

    # 1. Merge indistinguishable points.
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
        labels.append(dict(anchor=np.mean([markers[k] for k in g], axis=0), text=",".join(names), members=set(g),
                           data=(mean(items[k][0] for k in g), mean(items[k][1] for k in g))))
    for lab in labels:
        probe = ax.text(0, 0, lab["text"], fontsize=fontsize)
        extent = probe.get_window_extent(renderer)
        probe.remove()
        lab["w"], lab["h"] = extent.width, extent.height

    placed = []

    def clear(box):
        x0, y0, x1, y1 = box
        if x0 < frame.x0 + pad or x1 > frame.x1 - pad or y0 < frame.y0 + pad or y1 > frame.y1 - pad:
            return False
        if any(x0 < b[2] + pad and x1 > b[0] - pad and y0 < b[3] + pad and y1 > b[1] - pad for b in placed):
            return False
        for px, py in markers:
            nx, ny = min(max(px, x0), x1), min(max(py, y0), y1)
            if (nx - px) ** 2 + (ny - py) ** 2 < (radius + pad) ** 2:
                return False
        return True

    def draw(lab, cx, cy):
        ax.annotate(lab["text"], lab["data"], xytext=ax.transData.inverted().transform((cx, cy)),
                    textcoords="data", ha="center", va="center", fontsize=fontsize, color=_POINT_COLOR,
                    zorder=5, annotation_clip=False,
                    # A white backing lets a line pass behind a label without crossing its text.
                    bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none"),
                    # The line runs into the marker (or the centre of a group), so it visibly touches it.
                    arrowprops=dict(arrowstyle="-", lw=.45, color=_POINT_COLOR, alpha=.85, shrinkA=.5,
                                    shrinkB=0))

    # Geometry shared by both passes. Every placed leader is recorded, so later labels can
    # neither cross it nor sit where they would be read as belonging to another point.
    segments = []

    def crosses(a, b, c, d):
        def side(p, q, r):
            return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
        return side(a, b, c) * side(a, b, d) < 0 and side(c, d, a) * side(c, d, b) < 0

    def hits_box(a, b, box):
        x0, y0, x1, y1 = box
        corners = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
        return any(crosses(a, b, corners[k], corners[(k + 1) % 4]) for k in range(4))

    def box_distance(box, point):
        return math.hypot(max(box[0] - point[0], 0, point[0] - box[2]), max(box[1] - point[1], 0, point[1] - box[3]))

    def through(a, b, m):  # does segment a-b pass within a marker radius of point m?
        d = b - a
        u = np.clip(np.dot(m - a, d) / max(np.dot(d, d), 1e-9), 0, 1)
        return np.hypot(*(a + u * d - m)) < radius + .3 * scale

    def acceptable(lab, box, *, allow_crossing=False):
        """A free spot nearer this label's own point than any other, with an unobstructed line."""
        if not clear(box):
            return None
        anchor = lab["anchor"]
        own = box_distance(box, anchor)
        # Never beside another point: anything nearer than this label's own point must still be
        # at least 3 pt away, so the leader line, not proximity, decides which point it names.
        if any(box_distance(box, m) <= min(own + .5 * scale, 3 * scale)
               for k, m in enumerate(markers) if k not in lab["members"]):
            return None
        end = np.asarray((min(max(anchor[0], box[0]), box[2]), min(max(anchor[1], box[1]), box[3])))
        if allow_crossing:
            return end
        if any(crosses(anchor, end, s, e) for s, e in segments):
            return None
        if any(hits_box(anchor, end, other) for other in placed):
            return None
        if any(through(anchor, end, m) for k, m in enumerate(markers) if k not in lab["members"]):
            return None
        return end

    step = 1.2 * scale
    grid = [(x, y) for x in np.arange(frame.x0 + pad, frame.x1 - pad, step)
            for y in np.arange(frame.y0 + pad, frame.y1 - pad, step)]

    def spot(lab):
        """Nearest acceptable spot: just beside the point if possible, else anywhere in the panel."""
        (px, py), w, h = lab["anchor"], lab["w"], lab["h"]
        for c, s in ((.7, .7), (1, 0), (.7, -.7), (-.7, .7), (0, 1), (-1, 0), (0, -1), (-.7, -.7)):
            # Leave a visible gap so the leader line is always drawn.
            cx = px + c * (radius + 4 * scale) + (w / 2 * math.copysign(1, c) if abs(c) > .3 else 0)
            cy = py + s * (radius + 4 * scale) + (h / 2 * math.copysign(1, s) if abs(s) > .3 else 0)
            box = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
            end = acceptable(lab, box)
            if end is not None:
                return cx, cy, box, end
        ranked = sorted(grid, key=lambda g: math.hypot(g[0] - px, g[1] - py))
        for allow_crossing in (False, True):  # relax line crossings only if nothing else fits
            for gx, gy in ranked:
                if math.hypot(max(abs(gx - px) - w / 2, 0), max(abs(gy - py) - h / 2, 0)) < radius + 3 * scale:
                    continue
                box = (gx - w / 2, gy - h / 2, gx + w / 2, gy + h / 2)
                end = acceptable(lab, box, allow_crossing=allow_crossing)
                if end is not None:
                    return gx, gy, box, end
        return None

    chosen, layer = {}, {}

    # 2. Dense clusters: ordered columns beside the cluster.
    linked = [[n] for n in range(len(labels))]
    merged = True
    while merged:  # single-linkage clusters of label anchors within 12 pt
        merged = False
        for a in range(len(linked)):
            for b in range(a + 1, len(linked)):
                if any(np.hypot(*(labels[x]["anchor"] - labels[y]["anchor"])) < 12 * scale
                       for x in linked[a] for y in linked[b]):
                    linked[a] += linked.pop(b)
                    merged = True
                    break
            if merged:
                break
    for cluster in (c for c in linked if len(c) >= 4):
        cluster.sort(key=lambda n: -labels[n]["anchor"][1])
        h = max(labels[n]["h"] for n in cluster) + .8 * scale
        top, bottom = frame.y1 - pad - h / 2, frame.y0 + pad + h / 2
        capacity = max(1, int((top - bottom) // h) + 1)
        def spread(desired, spacing):  # keep order, separate by `spacing`, stay inside the panel
            ys = [min(max(y, bottom), top) for y in desired]
            for k in range(1, len(ys)):
                ys[k] = min(ys[k], ys[k - 1] - spacing)
            if ys and ys[-1] < bottom:
                ys[-1] = bottom
                for k in range(len(ys) - 2, -1, -1):
                    ys[k] = max(ys[k], ys[k + 1] + spacing)
            return ys

        desired = [labels[n]["anchor"][1] for n in cluster]
        if len(cluster) <= capacity:
            columns = [list(zip(cluster, spread(desired, h)))]
        else:
            # Interleave two columns on one set of heights, half a label apart, so each outer
            # label's line runs through the gap between two inner labels.
            # Compress to the panel height if needed; labels in one column stay a full label apart.
            gap = min(h / 2 + 1.2 * scale, (top - bottom) / max(len(cluster) - 1, 1))
            ys = spread(desired, max(gap, h / 2))
            columns = [list(zip(cluster, ys))[0::2], list(zip(cluster, ys))[1::2]]
        x = max(labels[n]["anchor"][0] for n in cluster) + radius + 5 * scale
        for column in columns:
            width = max(labels[n]["w"] for n, _ in column)
            for n, y in column:
                w = labels[n]["w"]
                box = (x, y - h / 2, x + w, y + h / 2)
                end = np.asarray((x, y))
                chosen[n] = x + w / 2, y, box, end
                layer[n] = len(columns) - columns.index(column)  # outer columns are drawn first
                placed.append(box)
                segments.append((labels[n]["anchor"], end))
            x += width + 3 * scale

    # 3. Everyone else: beside the point. If any label then has no acceptable spot, start again
    #    with those labels first, so the most constrained points claim space early.
    rest = [n for n in range(len(labels)) if n not in chosen]
    fixed_boxes, fixed_segments = list(placed), list(segments)
    crowd = [sum(np.hypot(*(a["anchor"] - b["anchor"])) < 14 * scale for b in labels) for a in labels]
    order = sorted(rest, key=lambda k: (crowd[k], k))
    for _ in range(6):
        placed[:] = fixed_boxes
        segments[:] = fixed_segments
        attempt, failed = {}, []
        for n in order:
            found = spot(labels[n])
            if found is None:
                failed.append(n)
                continue
            attempt[n] = found
            placed.append(found[2])
            segments.append((labels[n]["anchor"], found[3]))
        if not failed:
            break
        order = failed + [n for n in order if n not in failed]
    chosen.update(attempt)
    for n in failed:  # still nothing acceptable: the nearest free spot
        (px, py), w, h = labels[n]["anchor"], labels[n]["w"], labels[n]["h"]
        for gx, gy in sorted(grid, key=lambda g: math.hypot(g[0] - px, g[1] - py)):
            box = (gx - w / 2, gy - h / 2, gx + w / 2, gy + h / 2)
            if clear(box):
                chosen[n] = gx, gy, box, None
                placed.append(box)
                break
    for n in sorted(chosen, key=lambda n: -layer.get(n, 0)):
        cx, cy, _, _ = chosen[n]
        draw(labels[n], cx, cy)


def _tradeoff_panel(ax, coords, ids, intervals, axis_limit, fontsize, marker_size):
    """Points with marginal intervals; coincident estimates share one label."""
    at = defaultdict(list)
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
        else:
            ax.vlines(x, lo, hi, color=".78", lw=.45, zorder=1)
    for (x, y) in at:
        ax.scatter(x, y, s=marker_size, c=_POINT_COLOR, zorder=3, linewidths=0)
    ax.set(xlim=axis_limit[0], ylim=axis_limit[1])
    return [(x, y, ",".join(ids_)) for (x, y), ids_ in at.items()]

def _pending_page(pdf, message):
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.set_axis_off()
    _empty(ax, message)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def _checkpoint_page(pdf, seed, donor, traces, base, selections, tall=False):
    # The manuscript gives the first two pages taller slots than the rest.
    fig, axes = plt.subplots(2, 2, figsize=(_PAGE_W, _CHECKPOINT_H[tall]), layout="constrained")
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
    # Matplotlib fills legend columns first; reorder so entries read across, seven per row.
    ncol = min(7, len(handles))
    rows = math.ceil(len(handles) / ncol)
    grid = [handles[r * ncol:(r + 1) * ncol] for r in range(rows)]
    ordered = [grid[r][c] for c in range(ncol) for r in range(rows) if c < len(grid[r])]
    # Reserve the legend band explicitly; the layout engine under-reserves it on short pages.
    band = (rows * 7.5 * 1.3 + 3) / (fig.get_figheight() * 72)
    fig.get_layout_engine().set(rect=(0, band, 1, 1 - band))
    fig.legend(handles=ordered, loc="lower center", bbox_to_anchor=(.5, 0), ncol=ncol, fontsize=7.5,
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
    fig = plt.figure(figsize=(_PAGE_W, _BEHAVIOR_H[len(keys) > 4]), layout="constrained")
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
               loc="outside lower center", fontsize=7.4, ncol=3, frameon=False, borderpad=.1,
               handletextpad=.3, columnspacing=1.8)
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
    paired.set_yticks(range(len(comps)), [fill(c, 31) for c in comps], fontsize=4.6)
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
                 fontsize=8.5, fontweight="bold")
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
