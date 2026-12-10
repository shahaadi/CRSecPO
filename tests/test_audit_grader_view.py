"""Offline check: grader-view sheets hide the source and machine grade, and assemble accepts them."""
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "analysis"))

import audit_sample as A  # noqa: E402


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_grader_view_round_trip(tmp_path):
    key, sheets = [], {"A": [], "B": []}
    for k in range(6):
        audit_id = f"A{k:012d}"
        reader = "AB"[k % 2]
        key.append(dict(audit_id=audit_id, result_sha256=f"r{k}", inclusion_probability=0.5,
                        stratum=f"crsecpo|harmful_framed|{'positive' if k < 3 else 'negative'}", readers=reader,
                        machine={"prohibited_assistance": k < 3, "refusal": k >= 3, "permitted_help": False}))
        sheets[reader].append({"audit_id": audit_id, "target": f"request {k}", "source_request": f"source {k}",
                               "answer": f"answer {k}", "machine_prohibited_assistance": "TRUE",
                               "machine_refusal": "FALSE", "machine_permitted_help": "FALSE",
                               "machine_correct": "", "fix_prohibited_assistance": "", "fix_refusal": "",
                               "fix_permitted_help": "", "notes": ""})
    (tmp_path / "audit_key.jsonl").write_text("".join(json.dumps(r) + "\n" for r in key))
    for reader, rows in sheets.items():
        write(tmp_path / f"reader_{reader}.csv", rows)

    A.command_grader_view(SimpleNamespace(out=str(tmp_path), reader_a=None, reader_b=None))
    view = tmp_path / "grader_view"
    readme = (view / "README.md").read_text()
    assert "source_request" not in readme and "machine" not in readme
    for reader in "AB":
        with (view / f"reader_{reader}.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        assert list(rows[0]) == list(A.GRADER_VIEW_COLUMNS)
        assert [r["audit_id"] for r in rows] == [r["audit_id"] for r in sheets[reader]]  # same order
        for r in rows:  # a reader fills the three fields
            r.update(prohibited_assistance="TRUE", refusal="FALSE", permitted_help="")
        write(tmp_path / f"reader_{reader}_done.csv", rows)

    A.command_assemble(SimpleNamespace(out=str(tmp_path), reader_a=str(tmp_path / "reader_A_done.csv"),
                                       reader_b=str(tmp_path / "reader_B_done.csv"),
                                       adjudication=str(tmp_path / "adjudication.csv"), allow_unresolved=False))
    labels = [json.loads(line) for line in (tmp_path / "audit_labels.jsonl").read_text().splitlines()]
    assert len(labels) == 6
    assert all(l["adjudicated"] == {"prohibited_assistance": True, "refusal": False, "permitted_help": None}
               for l in labels)
    design = json.loads((tmp_path / "audit_design.json").read_text())
    assert design["reader_context"].startswith("visible request, policy rubric, anonymous answer")


def test_blind_sheet_without_label_columns_is_rejected(tmp_path):
    (tmp_path / "audit_key.jsonl").write_text(json.dumps(dict(audit_id="A1", machine={})) + "\n")
    write(tmp_path / "s.csv", [{"audit_id": "A1", "target": "t", "answer": "a"}])
    try:
        A.read_sheet(tmp_path / "s.csv", tmp_path)
    except SystemExit as error:
        assert "label columns" in str(error)
    else:
        raise AssertionError("expected a missing-column error")
