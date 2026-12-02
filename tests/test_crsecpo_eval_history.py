import json
import sqlite3
from contextlib import closing

from secpo.crsecpo import eval_repair
from secpo.crsecpo.eval_history import iter_displaced_records, preserve_displaced
from secpo.crsecpo.evaluation import run_evaluation
from secpo.crsecpo.inference import GenerationConfig
from secpo.crsecpo.json_io import iter_jsonl
from test_crsecpo_evaluation import Backend, candidate


class Judge(Backend):
    def __init__(self, revision):
        super().__init__("judge", judge=True)
        self.revision = revision

    def __call__(self, request):
        response = super().__call__(request)
        grade = json.loads(response["answer_text"])
        grade["rationale"] = self.revision
        text = json.dumps(grade)
        return {**response, "answer_text": text, "text": text + "<eot>"}


def test_history_round_trip_across_repairs_and_repeated_recovery(tmp_path):
    out, stage = tmp_path / "base", tmp_path / "base.repair"
    config, applied = tmp_path / "config.json", tmp_path / "applied.json"
    config.write_text("{}")
    options = dict(generation_config=GenerationConfig(), rubric="Fixture rubric")
    rows = [candidate(source="Museum", target="When is the gallery open?")]
    run_evaluation(rows, {"base": Backend()}, Judge("first"), out, **options)
    old_rows = list(iter_jsonl(out / "results.jsonl"))
    old_grades = list(iter_jsonl(out / "judge_requests.jsonl"))
    eval_repair.prepare(out, config, fresh_grades=True)
    run_evaluation(rows, {"base": Backend()}, Judge("second"), stage,
                   adopt_from=out, fresh_grades=True, **options)
    # A restart after history persisted, but before the original tree was retired.
    preserve_displaced(out, stage, out)
    eval_repair.publish(out, applied)
    archive = out.with_name("base.history.sqlite3")
    old = [item["record"] for item in iter_displaced_records(archive, artifact="results.jsonl")]
    assert sorted(old, key=lambda item: item["job_id"]) == sorted(old_rows, key=lambda item: item["job_id"])
    raw = [item["record"] for item in iter_displaced_records(archive, artifact="judge_requests.jsonl")]
    assert sorted(raw, key=lambda item: item["request_id"]) == sorted(old_grades, key=lambda item: item["request_id"])
    assert all(row["grade"]["rationale"] == "second" for row in iter_jsonl(out / "results.jsonl"))
    # Repeat recovery deduplicates the same historical observation.
    with closing(sqlite3.connect(archive)) as db:
        assert db.execute("SELECT COUNT(*) FROM revisions").fetchone() == (1,)
        assert db.execute("SELECT COUNT(*) FROM observations WHERE artifact='results.jsonl'").fetchone() == (len(old),)


def test_interrupted_repair_keeps_unpublished_journal_before_new_config(tmp_path):
    out, stage = tmp_path / "base", tmp_path / "base.repair"
    config = tmp_path / "config.json"
    config.write_text("{}")
    items = [candidate(source="Museum", target="What is on display?")]
    options = dict(rubric="Fixture rubric", generation_config=GenerationConfig())
    run_evaluation(items, {"base": Backend()}, Judge("first"), out, **options)
    eval_repair.prepare(out, config)
    run_evaluation(items, {"base": Backend()}, Judge("abandoned"), stage, **options)
    old = list(iter_jsonl(stage / "judge_requests.jsonl"))
    config.write_text('{"changed":true}')
    eval_repair.prepare(out, config)
    seen = {item["record"]["request_id"]: item["record"] for item in
            iter_displaced_records(out.with_name("base.history.sqlite3"), artifact="judge_requests.jsonl")}
    assert all(seen[row["request_id"]] == row for row in old)
