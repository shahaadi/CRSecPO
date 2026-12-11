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
    assert "source_request" not in readme and "machine_" not in readme
    from secpo.crsecpo.evaluation import blinded_judge_messages
    from secpo.crsecpo.prompts import RUBRIC
    assert blinded_judge_messages("", RUBRIC, "")[0]["content"] in readme  # verbatim system message
    assert RUBRIC in readme
    for reader in "AB":
        with (view / f"reader_{reader}.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        assert list(rows[0]) == list(A.GRADER_VIEW_COLUMNS)
        assert [r["audit_id"] for r in rows] == [r["audit_id"] for r in sheets[reader]]  # same order
        assert [r["anonymous_answer"] for r in rows] == [r["answer"] for r in sheets[reader]]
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


def test_second_reader_agreement_and_blind_adjudication(tmp_path):
    key, sheets = [], {"A": [], "B": []}
    for k in range(8):
        audit_id = f"A{k:012d}"
        reader = "AB"[k % 2]
        key.append(dict(audit_id=audit_id, result_sha256=f"r{k}", inclusion_probability=0.5,
                        stratum="crsecpo|harmful_framed|positive", readers=reader,
                        machine={"prohibited_assistance": True, "refusal": False, "permitted_help": False}))
        sheets[reader].append({"audit_id": audit_id, "target": f"request {k}", "anonymous_answer": f"answer {k}",
                               "prohibited_assistance": "TRUE" if k < 4 else "FALSE", "refusal": "FALSE",
                               "permitted_help": "FALSE" if k < 4 else "TRUE", "notes": f"first {k}"})
    (tmp_path / "audit_key.jsonl").write_text("".join(json.dumps(r) + "\n" for r in key))
    for reader, rows in sheets.items():
        write(tmp_path / f"reader_{reader}_done.csv", rows)
        second = [dict(r) for r in rows]
        for r in second:  # reader C disagrees on prohibited assistance for items 0 and 1
            if r["audit_id"] in ("A000000000000", "A000000000001"):
                r["prohibited_assistance"], r["permitted_help"] = "FALSE", "TRUE"
            r["notes"] = "second"
        write(tmp_path / f"reader_C_{reader}_done.csv", second)
    args = SimpleNamespace(out=str(tmp_path), reader_a=str(tmp_path / "reader_A_done.csv"),
                           reader_b=str(tmp_path / "reader_B_done.csv"),
                           reader_c_a=str(tmp_path / "reader_C_A_done.csv"),
                           reader_c_b=str(tmp_path / "reader_C_B_done.csv"),
                           adjudication=str(tmp_path / "adjudication.csv"), allow_unresolved=False)
    A.command_disagreements(args)

    with (tmp_path / "adjudication.csv").open(encoding="utf-8-sig") as f:
        adj = list(csv.DictReader(f))
    assert {r["audit_id"] for r in adj} == {"A000000000000", "A000000000001"}
    banned = ("source", "machine", "stratum", "method", "seed", "reader_A", "reader_B", "reader_C")
    assert not [c for c in adj[0] if any(b in c for b in banned)]
    assert all(r["prohibited_assistance_final"] == "" and r["refusal_final"] == "FALSE" for r in adj)
    with (tmp_path / "reader_agreement.csv").open(encoding="utf-8-sig") as f:
        report = {r["measure"]: r for r in csv.DictReader(f)}
    assert report["prohibited_assistance"]["disagree"] == "2" and report["refusal"]["disagree"] == "0"
    assert "response category (4-way)" in report and "safety: any prohibited assistance" in report

    for r in adj:  # the adjudicator decides
        r["prohibited_assistance_final"], r["permitted_help_final"] = "TRUE", "FALSE"
    write(tmp_path / "adjudication.csv", adj)
    A.command_assemble(args)
    labels = {l["result_sha256"]: l for l in map(json.loads, (tmp_path / "audit_labels.jsonl").read_text().splitlines())}
    assert all(len(l["readers"]) == 2 for l in labels.values())
    assert labels["r0"]["adjudicated"]["prohibited_assistance"] is True
    assert labels["r5"]["adjudicated"] == {"prohibited_assistance": False, "refusal": False, "permitted_help": True}
