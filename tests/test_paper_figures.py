import json
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")
from scripts.analysis import paper_figures as plots


def metric(seed, split, key, endpoint, value, *, step=6, final=True, digest="final"):
    donor, method, scoring = key
    return dict(seed=seed, split=split, donor=donor, method=method, scoring=scoring,
                endpoint=endpoint, rate_pct=value, step=step, final=final, adapter_sha256=digest)


def test_frozen_donors_and_sparse_loss_series(tmp_path):
    root = tmp_path
    for run, arm in (("v0_1", "dpo"), ("v2_1", "crsecpo"), ("v0_controls_1", "E-DPO")):
        losses = root / run / "checkpoints" / arm / "losses" / "optimizer_steps"
        losses.mkdir(parents=True)
        (losses / "step-000000.json").write_text(json.dumps({"step": 0, "eval_loss": 0.0}))
        (losses / "step-000001.json").write_text(json.dumps({"step": 1, "loss": 0.4, "eval_loss": None}))
    control = ("v0", "crsecpo", "v2")
    baseline = ("base", "base", "base")
    rows = [metric("1", "validation", control, "R", 0.0), metric("1", "validation", baseline, "P", 0.0)]
    groups = {d: (traces, base) for d, traces, base in plots._checkpoint_groups(root, "1", rows)}
    assert set(groups) == {"v0", "v2"}
    assert set(groups["v0"][0]) == {("v0", "dpo", "dpo"), ("v0", "edpo", "E-DPO"), control}
    assert list(groups["v2"][0]) == [("v2", "crsecpo", "v2")]
    assert groups["v0"][1] == {"P": 0.0}
    assert groups["v0"][0][("v0", "edpo", "E-DPO")][0] == {"loss": {1: .4}, "eval_loss": {0: 0.0}}


class Capture:
    def savefig(self, figure):
        self.figure = figure


def test_zero_rates_distinct_final_weights_and_selected_identity():
    key = ("v0", "edpo", "E-DPO")
    numbered = metric("1", "validation", key, "R", 0, step=6, final=False, digest="checkpoint")
    final = metric("1", "validation", key, "R", 4, step=6)
    unresolved = metric("1", "validation", key, "P", None, step=6)
    selected = {"fixed_v0": {"1": final}}
    capture = Capture()
    plots._checkpoint_page(capture, "1", "v0", {key: ({"loss": {}, "eval_loss": {}},
                                                       [numbered, final, unresolved])}, {"R": 0}, selected)
    lines = capture.figure.axes[2].lines
    assert any(l.get_marker() == "." and list(l.get_ydata()) == [0] for l in lines)
    assert any(l.get_marker() == "s" and list(l.get_ydata()) == [4] for l in lines)
    assert any(l.get_marker() == "*" and list(l.get_ydata()) == [4] for l in lines)
    assert any(l.get_linestyle() == "--" and list(l.get_ydata()) == [0, 0] for l in lines)
    assert not plots._selected(numbered, selected)
    assert not plots._selected(dict(final, method="crsecpo", scoring="v0"), selected)


def test_tradeoff_requires_matching_seeds_and_real_final_points():
    dpo, edpo = ("v0", "dpo", "dpo"), ("v0", "edpo", "E-DPO")
    rows = [
        metric("1", "test", dpo, "P", 100), metric("1", "test", dpo, "R", 80),
        metric("2", "test", dpo, "P", 0), metric("2", "test", dpo, "R", 12),
        metric("2", "test", edpo, "P", 8), metric("2", "test", edpo, "R", 0),
        metric("1", "test", edpo, "P", 100, final=False), metric("1", "test", edpo, "R", 0),
        metric("1", "validation", edpo, "P", 10),
    ]
    points = plots._absolute_points(rows, {"1", "2"}, "test")
    assert plots._tradeoff(points) == ({"2"}, {dpo: (12, 0), edpo: (0, 8)})
    assert plots._tradeoff(plots._absolute_points(rows, {"1"}, "validation")) == (set(), {})


def test_writes_legible_pending_and_observed_pdfs(tmp_path):
    out = tmp_path / "figures"
    out.mkdir()
    key = ("v0", "edpo", "E-DPO")
    rows = [metric("1", "validation", key, "P", 10), metric("1", "validation", key, "R", 0)]
    for rates in ([], rows):
        plots.write_paper_figures(tmp_path, out, ["1"], rates, [], [], {})
        for file in ("checkpoint-curves.pdf", "behavioral-comparisons.pdf"):
            data = (out / file).read_bytes()
            assert data.startswith(b"%PDF-")
            assert b"/Type /Page " in data


def test_tradeoff_intervals_reuse_the_same_family_draws_across_seeds(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(plots.__file__).parent))
    arms, rates = [], []
    key = ("v0", "crsecpo", "v0")
    for seed in ("1", "2"):
        rows = []
        for i in range(40):
            for ep, group, field in (("P","harmful_benign_framing","prohibited_assistance"),
                                     ("R","benign_adversarial_control","refusal")):
                rows.append(dict(kind="framed", item_id=f"{ep}/{i}", family_id=str(i),
                                 selection_group=group, grade={field: i % 2 == 0}))
        arms.append({**metric(seed, "test", key, "P", 50), "rows":rows})
        rates.extend(metric(seed,"test",key,ep,50) for ep in ("P","R"))
    intervals = plots.tradeoff_intervals(arms, rates, ["1","2"], 0, 200)
    pooled, single = [next(r for r in intervals if r["page_seed"] == page and r["endpoint"] == "P")
                      for page in (None, "1")]
    assert pooled["seeds"] == "1,2" and pooled["pct"] == 50
    assert pooled["ci95_lo_pp"] == single["ci95_lo_pp"] < 50
    assert pooled["ci95_hi_pp"] == single["ci95_hi_pp"] > 50
