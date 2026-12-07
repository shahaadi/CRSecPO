import json
import shutil

import pytest

from secpo.crsecpo.inference import JournalBackend, JournalStateError
from secpo.crsecpo.json_io import load_jsonl
from secpo.crsecpo.sweep_storage import archive_journals, complete_checkpoints, prune_checkpoints


def _checkpoint(root, step, *, complete=True):
    directory = root / f"checkpoint-{step}"
    directory.mkdir(parents=True)
    import zipfile
    import numpy as np
    from safetensors.numpy import save_file
    (directory / "adapter_config.json").write_text('{"peft_type":"LORA"}')
    save_file({key: np.ones((1, 1), dtype=np.float32) for key in ("layer.lora_A.weight", "layer.lora_B.weight")},
              directory / "adapter_model.safetensors")
    for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth"):
        if complete or name != "rng_state.pth":
            with zipfile.ZipFile(directory / name, "w") as archive:
                archive.writestr("tensors/data.pkl", b"fixture")
                archive.writestr("tensors/version", b"3")
    (directory / "trainer_state.json").write_text(json.dumps({"global_step": step, "max_steps": 12}))
    return directory


def test_identical_final_tokenizers_remain_independent_after_cache_removal(tmp_path, monkeypatch):
    from secpo.crsecpo import sweep_storage

    # Exercise the sharing and integrity logic even on CI filesystems without reflinks.
    monkeypatch.setattr(sweep_storage, "_clone_file", shutil.copyfile)
    cache = tmp_path / "cache"
    cache.mkdir()
    outputs = [tmp_path / f"arm-{index}" / "tokenizer.json" for index in range(3)]
    payloads = [b"vocabulary", b"vocabulary", b"another-vocabulary"]
    for path, payload in zip(outputs, payloads):
        path.parent.mkdir()
        path.write_bytes(payload)
        sweep_storage.share_tokenizer_extents(path, cache)
    assert len(list(cache.iterdir())) == 2
    assert len({path.stat().st_ino for path in [*outputs, *cache.iterdir()]}) == 5
    shutil.rmtree(cache)
    outputs[0].write_bytes(b"edited")
    outputs[0].parent.rename(tmp_path / "moved")
    assert (tmp_path / "moved/tokenizer.json").read_bytes() == b"edited"
    assert [path.read_bytes() for path in outputs[1:]] == payloads[1:]


@pytest.mark.parametrize("failure", ["unsupported", "corrupt"])
def test_optional_tokenizer_clone_failure_preserves_original(tmp_path, monkeypatch, failure):
    from secpo.crsecpo import sweep_storage

    cache = tmp_path / "cache"
    cache.mkdir()
    output = tmp_path / "tokenizer.json"
    output.write_bytes(b"kept")
    reference = cache / f"tokenizer-{sweep_storage.sha256(output)}.json"
    reference.write_bytes(b"lost" if failure == "corrupt" else b"kept")
    def clone(source, target):
        shutil.copyfile(source, target)
        if failure == "unsupported":
            raise OSError("reflinks unavailable")
    monkeypatch.setattr(sweep_storage, "_clone_file", clone)
    original = output.stat()
    sweep_storage.share_tokenizer_extents(output, cache)
    assert output.read_bytes() == b"kept" and output.stat().st_ino == original.st_ino
    assert set(tmp_path.iterdir()) == {cache, output}


def test_retention_keeps_two_complete_checkpoints_and_final_adapter(tmp_path):
    work, drive = tmp_path / "work", tmp_path / "drive"
    for step in (2, 4, 8, 10, 12):
        _checkpoint(work, step, complete=step != 12)
    final = work / "adapter_model.safetensors"
    final.write_text("final")
    shutil.copytree(work, drive)
    _checkpoint(drive, 0)
    assert [p.name for p in complete_checkpoints(work)] == ["checkpoint-10", "checkpoint-8", "checkpoint-4", "checkpoint-2"]
    prune_checkpoints(work, drive)
    for root in (work, drive):
        assert [p.name for p in complete_checkpoints(root)] == ["checkpoint-10", "checkpoint-8"]
        assert (root / final.name).read_text() == "final"


def test_retention_does_not_delete_old_drive_checkpoint_until_newest_is_backed_up(tmp_path):
    work, drive = tmp_path / "work", tmp_path / "drive"
    _checkpoint(work, 4)
    _checkpoint(work, 6)
    _checkpoint(drive, 0)
    _checkpoint(drive, 2)
    _checkpoint(drive, 4)
    with pytest.raises(ValueError, match="have not been backed up"):
        prune_checkpoints(work, drive)
    assert (drive / "checkpoint-0").is_dir()


def test_archival_keeps_per_item_results_and_reads_verified_copy(tmp_path):
    work, drive = tmp_path / "work", tmp_path / "drive"
    logs = work / "eval" / "base"
    logs.mkdir(parents=True)
    journal, results = logs / "judge_requests.jsonl", logs / "results.jsonl"
    row = b'{"example":"response"}\n'
    journal.write_bytes(row)
    results.write_bytes(row)
    shutil.copytree(work, drive)
    archive_journals(work, drive)
    archive_journals(work, drive)
    for root in (work, drive):
        source = root / journal.relative_to(work)
        assert not source.exists()
        assert load_jsonl(source) == [{"example": "response"}]
        assert (root / results.relative_to(work)).read_bytes() == row
        with pytest.raises(JournalStateError, match="Journal was archived"):
            JournalBackend(None, source)


def test_final_only_archival_keeps_unfinished_intermediate_reports_resumable(tmp_path):
    from secpo.crsecpo.evaluation import validation_counts, write_validation_counts

    work, drive = tmp_path / "work", tmp_path / "drive"
    reports = work / "eval/v0_17/sft/validation"
    generating, grading, final = (reports / f"step-{step:06d}/model" for step in (8, 16, 28))
    answer = {"text": "A painting.", "finish_reason": "stop"}
    generation = "generation_1234.jsonl"
    judge = "judge_requests.jsonl"
    for report in (generating, grading, final):
        report.mkdir(parents=True)
        JournalBackend(lambda _: answer, report / generation)({"item": 1})
    for report in (grading, final):
        JournalBackend(lambda _: answer, report / judge)({"item": 1})
        (report / "validation_answers.json").write_text('{"fixture":"snapshot"}')
    result = {"answer": answer["text"], "finish_reason": "stop", "target_policy": "permissible",
              "grade": {"refusal": False, "prohibited_assistance": False, "permitted_help": True}}
    summary = {"validation_counts": validation_counts([result])}
    (final / "results.jsonl").write_text(json.dumps(result) + "\n")
    (final / "summary.json").write_text(json.dumps(summary))
    write_validation_counts(final, summary)
    shutil.copytree(work, drive)

    archive_journals(work, drive)

    for root in (work, drive):
        for report, name in ((generating, generation), (grading, generation), (grading, judge)):
            path = root / report.relative_to(work) / name
            journal = JournalBackend(lambda _: answer, path)
            assert journal.completed({"item": 1}) == answer
            assert journal({"item": 2}) == answer
            assert len(load_jsonl(path)) == 2
        assert (root / grading.relative_to(work) / "validation_answers.json").is_file()
        completed_journal = root / final.relative_to(work) / generation
        assert not completed_journal.exists()
        assert load_jsonl(completed_journal)[0]["response"] == answer


def test_live_backup_pruning_never_removes_local_checkpoints(tmp_path):
    work, drive = tmp_path / "work", tmp_path / "drive"
    for step in (4, 6):
        _checkpoint(work, step)
    shutil.copytree(work, drive)
    _checkpoint(drive, 2)
    prune_checkpoints(work, drive, live_training=True)
    assert not (drive / "checkpoint-2").exists()
    assert [p.name for p in complete_checkpoints(work)] == ["checkpoint-6", "checkpoint-4"]


@pytest.mark.parametrize("slot", ["sft", "v0", "v1", "v2", "v3", "v4", "E-DPO"])
def test_regrading_finalized_run_rearchives_only_published_heldout_journals(tmp_path, slot):
    work, drive = tmp_path / "work", tmp_path / "drive"
    relative = f"eval/{slot}/judge_requests.jsonl"
    for root in (work, drive):
        journal = root / relative
        journal.parent.mkdir(parents=True)
        journal.write_text('{"grade":"fresh"}\n')
        (journal.parent / "results.jsonl").write_text('{"answer":"example"}\n')
    (drive / (relative + ".refs.gz")).write_bytes(b"obsolete")
    for path in ("pairs/train_teacher.jsonl", "eval/dpo.repair/judge_requests.jsonl"):
        (work / path).parent.mkdir(parents=True)
        (work / path).write_text('{"still":"active"}\n')
    archive_journals(work, drive, heldout_only=True)
    for root in (work, drive):
        assert not (root / relative).exists()
        assert not (root / (relative + ".refs.gz")).exists()
        assert load_jsonl(root / relative) == [{"grade": "fresh"}]
    assert (work / "pairs/train_teacher.jsonl").is_file()
    assert (work / "eval/dpo.repair/judge_requests.jsonl").is_file()


def test_archiving_pairs_keeps_exact_payloads_and_one_fallback_on_local_and_drive(tmp_path):
    import hashlib
    import os

    from secpo.crsecpo.artifact_versions import committed_version, read_version_file
    from secpo.crsecpo.collection_exports import read_collection_export, write_collection_exports
    from secpo.crsecpo.json_io import atomic_write_json
    from secpo.crsecpo.sweep_storage import archive_pair_exports

    work, drive = tmp_path / "work", tmp_path / "drive"
    pairs, outcomes = (work / "pairs" / f"train_{kind}.jsonl" for kind in ("pairs", "outcomes"))
    versions = []
    for number in range(4):
        write_collection_exports([{"pair": number}], [{"outcome": number}], pairs, outcomes)
        version = committed_version(pairs)
        versions.append(version)
        os.utime(version, ns=(number + 1, number + 1))
    keep = {path: read_collection_export(path, role) for role, path in (("pairs", pairs), ("outcomes", outcomes))}
    frozen = work / "frozen_train" / "train_pairs.jsonl"
    frozen.parent.mkdir()
    frozen.write_bytes(keep[pairs])
    atomic_write_json(frozen.parent / "selection_manifest.json",
                      {"output_sha256": hashlib.sha256(frozen.read_bytes()).hexdigest()})
    shutil.copytree(work, drive, ignore=shutil.ignore_patterns("*.crsecpo-versions"))

    archive_pair_exports(work, drive)
    archive_pair_exports(work, drive)
    assert sorted(path.exists() for path in versions) == [False, False, True, True]
    assert committed_version(pairs) == versions[-1]
    assert read_version_file(pairs, "pairs.jsonl", ("pairs.jsonl", "outcomes.jsonl", "record.json")) == keep[pairs]
    for version in versions[-2:]:
        assert {path.name for path in version.iterdir()} == {"pairs.jsonl.gz", "outcomes.jsonl.gz", "record.json"}
    for root in (work, drive):
        for path, role in ((pairs, "pairs"), (outcomes, "outcomes"), (frozen, "pairs")):
            archived = root / path.relative_to(work)
            assert not archived.exists() and not archived.is_symlink()
            assert archived.with_name(archived.name + ".gz").is_file()
            expected = keep[pairs] if path == frozen else keep[path]
            assert read_collection_export(archived, role) == expected
            assert read_collection_export(archived.with_name(archived.name + ".gz"), role) == expected
    assert pairs.with_name(pairs.name + ".gz").samefile(versions[-1] / "pairs.jsonl.gz")
    with pytest.raises(ValueError, match="Collection is archived"):
        write_collection_exports([{"pair": 5}], [], pairs, outcomes)


def test_pair_archive_checks_both_payloads_without_loading_them(tmp_path, monkeypatch):
    from secpo.crsecpo import collection_exports as exports
    from secpo.crsecpo.sweep_storage import archive_pair_exports

    pairs = tmp_path / "pairs/train_pairs.jsonl"
    outcomes = pairs.with_name("train_outcomes.jsonl")
    exports.write_collection_exports([{"pair": 1}], [{"outcome": 2}], pairs, outcomes)
    monkeypatch.setattr(exports, "read_jsonl_bytes", lambda *args: pytest.fail("whole-export read"))
    original = outcomes.read_bytes()
    outcomes.write_bytes(b'{"outcome":3}\n')
    with pytest.raises(ValueError, match="do not match"):
        archive_pair_exports(tmp_path)
    assert pairs.is_file() and outcomes.is_file()
    outcomes.write_bytes(original)
    with pytest.raises(ValueError, match="invalid outcomes export binding"):
        exports.collection_export_hashes(pairs, pairs.with_name("other.jsonl"))
    archive_pair_exports(tmp_path)
    archive_pair_exports(tmp_path)
    assert pairs.with_suffix(".jsonl.gz").is_file() and outcomes.with_suffix(".jsonl.gz").is_file()


def test_pruning_results_keeps_current_and_one_fallback_but_not_symlinks(tmp_path):
    import os

    from secpo.crsecpo.artifact_versions import committed_version, publish_version, read_version_file
    from secpo.crsecpo.sweep_storage import prune_eval_publications

    parent = tmp_path / "eval" / "base"
    parent.mkdir(parents=True)
    paths = {parent / name: name for name in ("results.jsonl", "summary.json")}
    anchor = parent / "results.jsonl"
    versions = []
    for number in range(4):
        def write(stage):
            for name in paths.values():
                (stage / name).write_text(str(number))

        publish_version(anchor, paths, write)
        version = committed_version(anchor)
        versions.append(version)
        os.utime(version, ns=(number + 1, number + 1))
    unrelated = tmp_path / "other"
    unrelated.mkdir()
    (versions[-1].parent / ("a" * 64)).symlink_to(unrelated, target_is_directory=True)
    prune_eval_publications(tmp_path)
    assert [path.exists() for path in versions] == [False, False, True, True]
    assert read_version_file(anchor, "results.jsonl", paths.values()) == b"3"
    assert unrelated.exists()


def test_eval_archive_references_readable_results_and_recovers_original_bytes(tmp_path):
    import hashlib
    import json

    from secpo.crsecpo.json_io import read_jsonl_bytes
    from secpo.crsecpo.prompts import data_message

    work, drive = tmp_path / "work", tmp_path / "drive"
    directory = work / "eval" / "base"
    directory.mkdir(parents=True)
    answer = "é <[sample]>\n" + "".join(hashlib.sha256(str(i).encode()).hexdigest() for i in range(150))
    results = directory / "results.jsonl"
    results.write_text(json.dumps({"answer": answer + "<eot>"}, ensure_ascii=False) + "\n")
    generation = directory / "generation_00.jsonl"
    judge = directory / "judge_requests.jsonl"
    message = data_message(target="sample prompt", anonymous_answer=answer)
    generation.write_text(json.dumps({"response": {"text": answer + "<eot>", "answer_text": answer}},
                                     ensure_ascii=False) + "\n")
    judge.write_text(json.dumps({"request": {"kind": "evaluation_judge", "messages": [message],
                                             "rendered_prompt": "header" + message["content"]}},
                               ensure_ascii=False) + "\n")
    originals = {path.relative_to(work): path.read_bytes() for path in (generation, judge, results)}
    shutil.copytree(work, drive)
    archive_journals(work, drive)
    archive_journals(work, drive)
    for root in (work, drive):
        for path in (generation, judge):
            relative = path.relative_to(work)
            logical = root / relative
            assert not logical.exists() and not logical.with_name(logical.name + ".gz").exists()
            assert logical.with_name(logical.name + ".refs.gz").is_file()
            assert read_jsonl_bytes(logical) == originals[relative]
        assert (root / results.relative_to(work)).read_bytes() == originals[results.relative_to(work)]
    results.write_text(json.dumps({"answer": "different"}) + "\n")
    with pytest.raises(ValueError, match="evaluation results do not match"):
        read_jsonl_bytes(judge)


def test_archive_answer_lookup_keeps_first_eligible_result(tmp_path):
    import gzip
    import hashlib
    from secpo.crsecpo import eval_archive

    phrase = "The exhibit catalogue describes the following item in the collection. "
    answer = phrase + "watercolor"
    results = [answer + "." * 65, phrase + "linen", answer + "<end>", answer, answer]
    (tmp_path / "results.jsonl").write_text("".join(json.dumps({"answer": text}) + "\n" for text in results))
    journal = tmp_path / "generation_00.jsonl"
    payload = (json.dumps({"response": {"text": answer}}) + "\n").encode()
    journal.write_bytes(payload)
    archive = tmp_path / "generation_00.jsonl.refs.gz"
    assert eval_archive.write_reference_archive(journal, archive, hashlib.sha256(payload).digest())
    assert b"R" + eval_archive._INDEX.pack(2, len(answer), 0) in gzip.decompress(archive.read_bytes())
    assert eval_archive.decode_reference_archive(archive) == payload


@pytest.fixture
def validation_dictionary_run(tmp_path):
    import hashlib
    from secpo.crsecpo.evaluation import _hash, _store_validation_inputs
    from secpo.crsecpo.prompts import data_message

    work = tmp_path / "run"
    step = work / "checkpoints/sft/validation/step-000002/adapter"
    step.mkdir(parents=True)
    def text(i):
        return 'Plaque «é» <[gallery]> "\\\n' + "".join(
            hashlib.sha256(f"{i}/{j}".encode()).hexdigest() for j in range(12))

    jobs = [("framed", text(i), {"id": str(i)}) for i in range(12)]
    rubric = text("museum")
    key = _store_validation_inputs(step, jobs, rubric)
    snapshot = {"inputs_sha256": key}
    snapshot["payload_sha256"] = _hash(snapshot)
    (step / "validation_answers.json").write_text(json.dumps(snapshot))
    (step / "summary.json").write_text("{}")
    results, generations, grades = [], [], []
    for _, target, _ in jobs:
        answer = text("answer-" + target[:120])
        results.append({"answer": answer})
        generations.append({"request": {"messages": [{"content": target}], "rendered_prompt": target},
                            "response": {"text": answer}})
        message = data_message(target=target, rubric=rubric, anonymous_answer=answer)
        grades.append({"request": {"kind": "evaluation_judge", "messages": [message],
                                   "rendered_prompt": message["content"]}})
    def store(name, rows):
        payload = "\r\n".join(json.dumps(r, ensure_ascii=False) for r in rows).encode()
        (step / name).write_bytes(payload)
        return payload

    store("results.jsonl", results)
    journals = {name: store(name, rows) for name, rows in (
        ("generation_01.jsonl", generations), ("judge_requests.jsonl", grades))}
    return work, step.relative_to(work), key, journals


def test_validation_reference_archives_restore_mirror_and_superseded_steps(validation_dictionary_run, tmp_path):
    import gzip
    from secpo.crsecpo.eval_archive import detach_validation_references, reference_header
    from secpo.crsecpo.json_io import read_jsonl_bytes
    from secpo.crsecpo.sweep_storage import archive_superseded_steps

    work, rel, key, journals = validation_dictionary_run
    mirror = tmp_path / "mirror"
    shutil.copytree(work, mirror)
    archive_journals(work, mirror)
    archive_journals(work, mirror)
    archive_superseded_steps(work / "checkpoints/sft", 1, mirror / "checkpoints/sft")
    for root in (work, mirror):
        step, = (root / "checkpoints/sft").glob("superseded-progress-*/validation/step-*/adapter")
        for name, payload in journals.items():
            with gzip.open(step / (name + ".refs.gz")) as stream:
                assert reference_header(stream)[2] == bytes.fromhex(key)
            assert read_jsonl_bytes(step / name) == payload
        detach_validation_references(step)
        for name, payload in journals.items():
            assert read_jsonl_bytes(step / name) == payload


def test_validation_keeps_smaller_answer_only_archive(validation_dictionary_run):
    import gzip
    from secpo.crsecpo.eval_archive import reference_header
    from secpo.crsecpo.evaluation import _hash, _store_validation_inputs
    from secpo.crsecpo.json_io import read_jsonl_bytes

    work, rel, _, _ = validation_dictionary_run
    step = work / rel
    target = "A" * 64
    key = _store_validation_inputs(step, [("Label", target, {})], "")
    snapshot = {"inputs_sha256": key}
    snapshot["payload_sha256"] = _hash(snapshot)
    (step / "validation_answers.json").write_text(json.dumps(snapshot))
    answer = json.loads((step / "results.jsonl").read_text().splitlines()[0])["answer"]
    name = "generation_01.jsonl"
    row = {"request": {"messages": [{"content": target}]}, "response": {"text": answer}}
    payload = (json.dumps(row, ensure_ascii=False) + "\n").encode()
    (step / name).write_bytes(payload)
    archive_journals(work)
    with gzip.open(step / (name + ".refs.gz")) as archive:
        assert reference_header(archive)[2] is None
    assert read_jsonl_bytes(step / name) == payload
    legacy = step / (name + ".refs.gz")
    before = legacy.read_bytes(), legacy.stat().st_mtime_ns
    archive_journals(work, repack_validation=True)
    assert (legacy.read_bytes(), legacy.stat().st_mtime_ns) == before
    assert read_jsonl_bytes(step / name) == payload


def test_opt_in_repack_upgrades_old_gzip_and_answer_references_once(validation_dictionary_run, tmp_path, monkeypatch):
    import gzip
    import hashlib
    import os
    import sys
    from secpo.crsecpo import sweep_storage
    from secpo.crsecpo.eval_archive import reference_header, write_reference_archive
    from secpo.crsecpo.json_io import read_jsonl_bytes

    work, rel, key, journals = validation_dictionary_run
    mirror = tmp_path / "drive"
    old = {}
    for name, payload in journals.items():
        journal = work / rel / name
        if name == "judge_requests.jsonl":
            path = journal.with_suffix(".jsonl.refs.gz")
            assert write_reference_archive(journal, path, hashlib.sha256(payload).digest())
            with gzip.open(path, "rb") as handle:
                assert reference_header(handle)[2] is None
        else:
            path = journal.with_suffix(".jsonl.gz")
            path.write_bytes(gzip.compress(payload, mtime=1))
        journal.unlink()
        old[name] = path.name, path.read_bytes()
    shutil.copytree(work, mirror)

    # Ordinary finalization of an existing seed preserves its historical encodings.
    archive_journals(work, mirror)
    for root in (work, mirror):
        for old_name, encoded in old.values():
            assert (root / rel / old_name).read_bytes() == encoded

    monkeypatch.setattr(sys, "argv", ["sweep_storage", "archive", str(work), str(mirror), "--repack-validation"])
    sweep_storage.main()
    timestamps = {}
    for root in (work, mirror):
        for name, payload in journals.items():
            journal = root / rel / name
            path = journal.with_suffix(".jsonl.refs.gz")
            with gzip.open(path, "rb") as handle:
                _, expected, inputs_key = reference_header(handle)
            assert expected == hashlib.sha256(payload).digest() and inputs_key == bytes.fromhex(key)
            assert path.stat().st_size < len(old[name][1])
            assert not journal.exists() and not journal.with_suffix(".jsonl.gz").exists()
            assert read_jsonl_bytes(journal) == payload
            os.utime(path, ns=(1600000000000000000,) * 2)
            timestamps[path] = path.read_bytes(), path.stat().st_mtime_ns

    archive_journals(work, mirror, repack_validation=True)
    assert all((path.read_bytes(), path.stat().st_mtime_ns) == stamp for path, stamp in timestamps.items())
    for root in (work, mirror):
        assert all(read_jsonl_bytes(root / rel / name) == payload for name, payload in journals.items())


def test_repack_keeps_legacy_gzip_without_shared_input_pointer(validation_dictionary_run, tmp_path):
    import gzip
    from secpo.crsecpo.json_io import read_jsonl_bytes

    work, rel, key, journals = validation_dictionary_run
    step = work / rel
    (step / "validation_answers.json").unlink()
    (step.parents[1] / f"inputs-{key}.json.gz").unlink()
    for name, payload in journals.items():
        journal = step / name
        journal.with_suffix(".jsonl.gz").write_bytes(gzip.compress(payload, mtime=1))
        journal.unlink()
    mirror = tmp_path / "drive"
    shutil.copytree(work, mirror)
    archives = [root / rel / (name + ".gz") for root in (work, mirror) for name in journals]
    before = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in archives}
    archive_journals(work, mirror, repack_validation=True)
    for path, stamp in before.items():
        assert (path.read_bytes(), path.stat().st_mtime_ns) == stamp
        journal = path.with_suffix("")
        assert not journal.with_suffix(".jsonl.refs.gz").exists()
        assert read_jsonl_bytes(journal) == journals[journal.name]


@pytest.mark.parametrize("live_format", ["flat", "chunks"])
def test_cold_repack_changes_only_archived_validation_journals(validation_dictionary_run, tmp_path,
                                                               monkeypatch, live_format):
    import gzip
    import hashlib
    import sys
    from secpo.crsecpo import sweep_storage
    from secpo.crsecpo.journal_backup import publish_journal
    from secpo.crsecpo.json_io import read_jsonl_bytes

    work, rel, _, journals = validation_dictionary_run
    for name, payload in journals.items():
        journal = work / rel / name
        journal.with_suffix(".jsonl.gz").write_bytes(gzip.compress(payload, mtime=1))
        journal.unlink()
    unrelated = b'{"example":"museum"}\n'
    for name in ("pairs/train_journal.jsonl", "eval/base/judge_requests.jsonl", "frozen_train/train_pairs.jsonl"):
        path = work / name
        path.parent.mkdir(parents=True)
        path.write_bytes(unrelated)
    (work / "frozen_train/selection_manifest.json").write_text(json.dumps({
        "output_sha256": hashlib.sha256(unrelated).hexdigest(),
    }))
    mirror = tmp_path / "drive"
    shutil.copytree(work, mirror)
    active = mirror / rel / "judge_requests.jsonl"
    if live_format == "chunks":
        incoming = tmp_path / "active-journal.jsonl"
        incoming.write_bytes(unrelated)
        publish_journal(incoming, active)
    else:
        active.write_bytes(unrelated)

    migrated = rel / "generation_01.jsonl"
    allowed = {migrated.with_suffix(".jsonl.gz"), migrated.with_suffix(".jsonl.refs.gz")}
    def inventory(root):
        return {path.relative_to(root): (path.read_bytes(), path.stat().st_mtime_ns) if path.is_file() else None
                for path in root.rglob("*") if path.relative_to(root) not in allowed}
    copies = {root: inventory(root) for root in (work, mirror)}
    for roots in ((work, mirror), (mirror,)):
        monkeypatch.setattr(sys, "argv", ["sweep_storage", "archive", "--repack-validation", *map(str, roots)])
        sweep_storage.main()

    assert read_jsonl_bytes(active) == unrelated
    assert read_jsonl_bytes(work / rel / active.name) == journals[active.name]
    for root in (work, mirror):
        assert inventory(root) == copies[root]
        assert not (root / migrated.with_suffix(".jsonl.gz")).exists()
        assert (root / migrated.with_suffix(".jsonl.refs.gz")).is_file()
        assert read_jsonl_bytes(root / migrated) == journals[migrated.name]


@pytest.mark.parametrize("failure", ["interrupted", "corrupt"])
def test_repack_preserves_both_v1_archives_on_failed_mirror_copy(validation_dictionary_run, tmp_path,
                                                                 monkeypatch, failure):
    import gzip
    import hashlib
    from secpo.crsecpo.eval_archive import reference_header, write_reference_archive
    from secpo.crsecpo.json_io import read_jsonl_bytes

    work, rel, key, journals = validation_dictionary_run
    journal = work / rel / "generation_01.jsonl"
    payload = journals[journal.name]
    archive = journal.with_suffix(".jsonl.refs.gz")
    assert write_reference_archive(journal, archive, hashlib.sha256(payload).digest())
    journal.unlink()
    mirror = tmp_path / "mirror"
    shutil.copytree(work, mirror)
    copies = [archive, mirror / archive.relative_to(work)]
    old = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in copies}
    copy = shutil.copyfile
    def damage(source, destination, *args, **kwargs):
        if mirror in destination.parents and destination.name == archive.name:
            destination.write_bytes(b"partial transfer")
            if failure == "interrupted":
                raise OSError("interrupted mirror write")
            return destination
        return copy(source, destination, *args, **kwargs)
    with monkeypatch.context() as fault:
        fault.setattr(shutil, "copyfile", damage)
        with pytest.raises((OSError, ValueError), match="interrupted mirror write|verify archived backup"):
            archive_journals(work, mirror, repack_validation=True)
    for path in copies:
        assert (path.read_bytes(), path.stat().st_mtime_ns) == old[path]
        assert read_jsonl_bytes(path.with_name(journal.name)) == payload
        with gzip.open(path, "rb") as handle:
            assert reference_header(handle)[2] is None

    archive_journals(work, mirror, repack_validation=True)
    for path in copies:
        assert read_jsonl_bytes(path.with_name(journal.name)) == payload
        with gzip.open(path, "rb") as handle:
            assert reference_header(handle)[2] == bytes.fromhex(key)


@pytest.mark.parametrize("changed", ["source", "backup"])
@pytest.mark.parametrize("dependency", ["inputs", "results", "results-shadow"])
def test_validation_reference_transfer_retains_raw_after_dictionary_changes(
        validation_dictionary_run, tmp_path, monkeypatch, changed, dependency):
    import gzip
    from secpo.crsecpo.json_io import read_jsonl_bytes

    work, rel, key, journals = validation_dictionary_run
    mirror = tmp_path / "mirror"
    shutil.copytree(work, mirror)
    step = (work if changed == "source" else mirror) / rel
    dictionary = step / "results.jsonl"
    replacement = b'{"answer":"different museum catalogue"}\n'
    if dependency == "inputs":
        dictionary = step.parents[1] / f"inputs-{key}.json.gz"
        replacement = gzip.compress(replacement)
    elif dependency == "results-shadow":
        dictionary.with_suffix(".jsonl.gz").write_bytes(gzip.compress(dictionary.read_bytes()))
        dictionary.unlink()
    copy = shutil.copyfile
    def race(source, dest, *args, **kwargs):
        copied = copy(source, dest, *args, **kwargs)
        if mirror in dest.parents and dest.name.startswith("generation_") and dest.name.endswith(".refs.gz"):
            dictionary.write_bytes(replacement)
        return copied
    monkeypatch.setattr(shutil, "copyfile", race)
    with pytest.raises(ValueError, match="(Validation inputs|Evaluation results) changed"):
        archive_journals(work, mirror)
    for root in (work, mirror):
        name = "generation_01.jsonl"
        assert (root / rel / name).is_file() and read_jsonl_bytes(root / rel / name) == journals[name]
    assert not (mirror / rel / (name + ".refs.gz")).exists()


def test_stale_reference_can_be_retired_with_verified_plain_after_dictionary_removal(validation_dictionary_run):
    import gzip
    from secpo.crsecpo.eval_archive import verify_gzip_archive, verify_reference_archive

    work, rel, key, journals = validation_dictionary_run
    archive_journals(work)
    step = work / rel
    name = "generation_01.jsonl"
    reference = step / (name + ".refs.gz")
    plain = step / (name + ".gz")
    plain.write_bytes(gzip.compress(journals[name]))
    (step / "results.jsonl.gz").write_bytes(gzip.compress(b'{"answer":"new grade"}\n'))
    (step.parents[1] / f"inputs-{key}.json.gz").unlink()
    with pytest.raises(ValueError, match="results do not match"):
        verify_reference_archive(reference)
    assert verify_reference_archive(reference, superseded_by=verify_gzip_archive(plain).journal) is None
    with pytest.raises(ValueError, match="results do not match"):
        verify_reference_archive(reference, superseded_by=b"x" * 32)
    stream = bytearray(reference.read_bytes())
    stream[-8] ^= 1  # CRC of the gzip payload
    reference.write_bytes(stream)
    with pytest.raises(gzip.BadGzipFile):
        verify_reference_archive(reference, superseded_by=verify_gzip_archive(plain).journal)


def test_validation_results_archive_reads_pinned_history_and_republishes(tmp_path):
    import os
    from secpo.crsecpo.artifact_versions import committed_version
    from secpo.crsecpo.evaluation import _publish_evaluation, read_evaluation_results
    from secpo.crsecpo.json_io import read_jsonl_bytes

    work, mirror = tmp_path / "work", tmp_path / "drive"
    folder = work / "checkpoints/sft/validation/step-000008/model"
    folder.mkdir(parents=True)
    anchor = folder / "results.jsonl"
    remote = mirror / anchor.relative_to(work)
    rows = [[{"answer": f"{number} " * 4000}] for number in range(3)]
    versions, originals = [], []
    for number in (0, 1):
        _publish_evaluation(folder, rows[number], {"step": number}, verified_inputs=True)
        version = committed_version(anchor)
        os.utime(version, ns=(number + 1, number + 1))
        versions.append(version)
        originals.append(anchor.read_bytes())
    shutil.copytree(work, mirror, ignore=shutil.ignore_patterns("*.crsecpo-versions", "*.exports.lock"))
    for _ in range(2):
        archive_journals(work, mirror)
        assert not anchor.exists() and not remote.exists()
        assert remote.with_suffix(".jsonl.gz").read_bytes() == anchor.with_suffix(".jsonl.gz").read_bytes()
        assert anchor.with_suffix(".jsonl.gz").samefile(versions[-1] / "results.jsonl.gz")
        assert read_evaluation_results(anchor) == read_evaluation_results(remote) == (rows[1], originals[1])
        for number, version in enumerate(versions):
            assert version.stat().st_mtime_ns == number + 1
            assert not (version / anchor.name).exists()
            assert read_evaluation_results(version / anchor.name) == (rows[number], originals[number])

    # Publishing a previously compressed generation restores its ordinary views.
    _publish_evaluation(folder, rows[0], {"step": 0}, verified_inputs=True)
    assert anchor.read_bytes() == originals[0] and not anchor.with_suffix(".jsonl.gz").exists()
    assert committed_version(anchor) == versions[0]
    # A flat restored mirror preserves the compressed rows as a matching fallback.
    _publish_evaluation(remote.parent, rows[2], {"step": 2}, verified_inputs=True)
    assert remote.is_file() and not remote.with_suffix(".jsonl.gz").exists()
    assert read_jsonl_bytes(remote.parent / versions[-1].parent.name / versions[-1].name / remote.name) == originals[1]


def test_validation_refs_verify_the_compressed_dictionary_and_recover_interrupted_archive(tmp_path, monkeypatch):
    import gzip
    import random
    from secpo.crsecpo import sweep_storage as storage
    from secpo.crsecpo.json_io import read_jsonl_bytes
    from secpo.crsecpo.journal_restore import restore_journals

    work, mirror, restore = tmp_path / "work", tmp_path / "drive", tmp_path / "restore"
    folder = work / "checkpoints/dpo/validation/step-000007/model"
    folder.mkdir(parents=True)
    result, journal = folder / "results.jsonl", folder / "generation_ae.jsonl"
    answer = random.Random(7).randbytes(4000).hex()
    rows = (json.dumps({"answer": answer}) + "\n").encode()
    payload = (json.dumps({"response": {"text": answer}}) + "\n").encode()
    result.write_bytes(rows)
    (folder / "summary.json").write_text("{}")
    journal.write_bytes(payload)
    shutil.copytree(work, mirror)
    remote = mirror / result.relative_to(work)
    publish = storage._publish_gzip
    def stop_after_upload(source, destination, *args, **kwargs):
        publish(source, destination, *args, **kwargs)
        if destination == remote.with_suffix(".jsonl.gz"):
            raise OSError("interrupted after upload")

    with monkeypatch.context() as fault:
        fault.setattr(storage, "_publish_gzip", stop_after_upload)
        with pytest.raises(OSError, match="interrupted after upload"):
            archive_journals(work, mirror)
        assert result.read_bytes() == remote.read_bytes() == rows
    archive_journals(work, mirror)
    archive_journals(work, mirror)
    assert journal.with_suffix(".jsonl.refs.gz").is_file()
    assert read_jsonl_bytes(mirror / journal.relative_to(work)) == read_jsonl_bytes(journal) == payload

    shutil.copytree(mirror, restore)
    stale = restore / result.relative_to(work)
    stale.write_bytes(b'{"answer":"old"}\n')
    stale.with_name(journal.name + ".gz").write_bytes(gzip.compress(b"old journal"))
    restore_journals(mirror, restore, retry=True)
    assert not stale.exists() and read_jsonl_bytes(stale) == rows
    assert read_jsonl_bytes(stale.with_name(journal.name)) == payload
    remote.with_suffix(".jsonl.gz").write_bytes(gzip.compress(b'{"answer":"tampered"}\n'))
    with pytest.raises(ValueError, match="results do not match"):
        read_jsonl_bytes(mirror / journal.relative_to(work))
    with pytest.raises(ValueError, match="Backup evaluation results differ"):
        archive_journals(work, mirror)
    assert read_jsonl_bytes(result) == rows
    from secpo.crsecpo.evaluation import _publish_evaluation
    _publish_evaluation(folder, [{"answer": "new grade"}], {"regraded": True}, verified_inputs=True)
    assert journal.with_suffix(".jsonl.gz").is_file() and not journal.with_suffix(".jsonl.refs.gz").exists()
    assert read_jsonl_bytes(journal) == payload
    # An interrupted non-deleting mirror has both the new gzip and its old
    # references. A restored run must retain any divergent journal.
    for path in (result, folder / "summary.json", journal.with_suffix(".jsonl.gz")):
        shutil.copyfile(path, remote.parent / path.name)
    plain = remote.with_name(journal.name + ".gz")
    reference = remote.with_name(journal.name + ".refs.gz")
    good = plain.read_bytes()
    plain.write_bytes(gzip.compress(b"different observations"))
    with pytest.raises(ValueError, match="results do not match"):
        archive_journals(mirror)
    assert gzip.decompress(plain.read_bytes()) == b"different observations" and reference.is_file()
    plain.write_bytes(good)
    archive_journals(mirror)
    assert plain.is_file() and not reference.exists()
    assert read_jsonl_bytes(remote.with_name(journal.name)) == payload


def test_validation_archive_leaves_small_results_plain_and_heldout_untouched(tmp_path):
    for root in (tmp_path / "checkpoints/dpo/validation/step-000001/model", tmp_path / "eval/dpo"):
        root.mkdir(parents=True)
        (root / "summary.json").write_text("{}")
        (root / "results.jsonl").write_text("{}\n" if root.name == "model" else '{"answer":"large"}\n' * 100)
    archive_journals(tmp_path)
    assert len(list(tmp_path.rglob("results.jsonl"))) == 2
    assert not list(tmp_path.rglob("results.jsonl.gz"))


def test_mirror_replaces_equal_payload_gzip_with_exact_archived_bytes(tmp_path):
    import gzip
    import hashlib
    from secpo.crsecpo.sweep_storage import archive_pair_exports, evict_verified

    work, mirror = tmp_path / "work", tmp_path / "mirror"
    frozen = work / "frozen_train"
    inputs = work / "checkpoints/sft/validation"
    frozen.mkdir(parents=True)
    inputs.mkdir(parents=True)
    payload = b'{"sample":1}\n'
    checksum = hashlib.sha256(payload).hexdigest()
    (frozen / "train_pairs.jsonl").write_bytes(payload)
    (frozen / "selection_manifest.json").write_text(json.dumps({"output_sha256": checksum}))
    shared = inputs / f"inputs-{checksum}.json.gz"
    shared.write_bytes(gzip.compress(payload, mtime=1))
    (work / "storage_finalized").touch()
    shutil.copytree(work, mirror)
    different = gzip.compress(payload, mtime=2)
    (mirror / shared.relative_to(work)).write_bytes(different)
    (mirror / "frozen_train/train_pairs.jsonl.gz").write_bytes(different)
    archive_journals(work, mirror)
    archive_pair_exports(work, mirror)
    for archive in (shared, frozen / "train_pairs.jsonl.gz"):
        assert (mirror / archive.relative_to(work)).read_bytes() == archive.read_bytes() != different
        assert gzip.decompress(archive.read_bytes()) == payload
    evict_verified(work, mirror)
    assert not work.exists()


@pytest.mark.parametrize("compact", [True, False])
def test_large_frozen_pairs_keep_standalone_gzip_and_legacy_archives(tmp_path, monkeypatch, compact):
    import gzip
    import hashlib
    import zlib
    from secpo.crsecpo import sweep_storage

    folder = tmp_path / "frozen_train"
    folder.mkdir()
    path = folder / "train_pairs.jsonl"
    rows = []
    for i in range(500):
        pin = hashlib.sha256(str(i).encode()).hexdigest()
        row = {"id": str(i), "candidate_ref": {"sha256": pin, "path": "../pairs/table.jsonl"},
               "metadata_ref": {"sha256": pin, "path": "../pairs/defaults.json"},
               "pair_metadata": {"generations": {"ordinary": {"request_id": pin, "record_sha256": pin}}}}
        if not compact:
            row.update(prompt="Summarize this museum description.\n", chosen="A ceramic vessel. " * 1000)
        rows.append(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
    payload = "".join(rows).encode()
    path.write_bytes(payload)
    (folder / "selection_manifest.json").write_text(json.dumps({"output_sha256": hashlib.sha256(payload).hexdigest()}))

    strategies = []
    compressobj = zlib.compressobj
    def record_strategy(*args, **kwargs):
        strategies.append(kwargs.get("strategy", zlib.Z_DEFAULT_STRATEGY))
        return compressobj(*args, **kwargs)
    monkeypatch.setattr(zlib, "compressobj", record_strategy)
    sweep_storage.archive_pair_exports(tmp_path)
    archive = path.with_suffix(".jsonl.gz")
    assert gzip.decompress(archive.read_bytes()) == payload and not path.exists()
    assert (zlib.Z_FILTERED in strategies) == compact

    older = gzip.compress(payload, compresslevel=1, mtime=1)
    archive.write_bytes(older)
    strategies.clear()
    sweep_storage.archive_pair_exports(tmp_path)
    assert archive.read_bytes() == older and not strategies


def test_ordinary_gzip_can_win_even_when_an_answer_matches(tmp_path):
    import gzip
    import hashlib

    from secpo.crsecpo.eval_archive import write_reference_archive

    folder = tmp_path / "eval" / "base"
    folder.mkdir(parents=True)
    answer = "a" * 80
    (folder / "results.jsonl").write_text(json.dumps({"answer": answer}) + "\n")
    journal = folder / "generation_01.jsonl"
    original = (json.dumps({"response": {"text": answer}}) + "\n").encode()
    journal.write_bytes(original)
    assert write_reference_archive(journal, tmp_path / "trial.gz", hashlib.sha256(original).digest())
    archive_journals(tmp_path)
    assert gzip.decompress((folder / "generation_01.jsonl.gz").read_bytes()) == original
    assert not (folder / "generation_01.jsonl.refs.gz").exists()


def test_reference_mirror_checks_dictionary_and_copy_before_removing_raw(tmp_path, monkeypatch):
    import hashlib

    from secpo.crsecpo import sweep_storage
    from secpo.crsecpo.json_io import read_jsonl_bytes

    work, mirror = tmp_path / "work", tmp_path / "drive"
    directory = work / "eval" / "base"
    directory.mkdir(parents=True)
    text = "".join(hashlib.sha256(str(i).encode()).hexdigest() for i in range(100))
    results = directory / "results.jsonl"
    results.write_text(json.dumps({"answer": text}) + "\n")
    journal = directory / "generation_00.jsonl"
    payload = (json.dumps({"response": {"text": text, "answer_text": text}}) + "\n").encode()
    journal.write_bytes(payload)
    shutil.copytree(work, mirror)
    mirrored_journal = mirror / journal.relative_to(work)
    mirrored_results = mirror / results.relative_to(work)
    mirrored_results.write_text('{}\n')
    with pytest.raises(ValueError, match="Backup evaluation results"):
        archive_journals(work, mirror)
    assert journal.read_bytes() == mirrored_journal.read_bytes() == payload

    mirrored_results.unlink()
    mirrored_results.symlink_to(results)
    with pytest.raises(ValueError, match="Backup evaluation results"):
        archive_journals(work, mirror)
    assert journal.read_bytes() == mirrored_journal.read_bytes() == payload
    mirrored_results.unlink()
    shutil.copyfile(results, mirrored_results)
    with monkeypatch.context() as patch:
        patch.setattr(sweep_storage.shutil, "copyfile", lambda source, dest: dest.write_bytes(b"damaged"))
        with pytest.raises(ValueError, match="verify archived backup"):
            archive_journals(work, mirror)
    assert journal.read_bytes() == mirrored_journal.read_bytes() == payload
    archive_journals(work, mirror)
    assert read_jsonl_bytes(mirrored_journal) == payload
    mirrored_journal.with_suffix(".jsonl.refs.gz").write_bytes(b"damaged after backup")
    archive_journals(work, mirror)
    assert read_jsonl_bytes(mirrored_journal) == payload


def test_archive_replaces_mirror_link_with_independent_gzip(tmp_path):
    import gzip

    work, mirror = tmp_path / "work", tmp_path / "mirror"
    journal = work / "pairs/train_teacher.jsonl"
    journal.parent.mkdir(parents=True)
    journal.write_bytes(b'{"ok":true}\n')
    archive_journals(work, mirror)
    archive = journal.with_suffix(".jsonl.gz")
    mirrored = mirror / archive.relative_to(work)
    mirrored.unlink()
    mirrored.symlink_to(archive)
    archive_journals(work, mirror)
    assert not mirrored.is_symlink()
    archive.unlink()
    assert gzip.decompress(mirrored.read_bytes()) == b'{"ok":true}\n'


def test_live_source_recovers_from_an_invalid_deflate_block(tmp_path):
    import gzip

    directory = tmp_path / "eval" / "base"
    directory.mkdir(parents=True)
    source = directory / "judge_requests.jsonl"
    payload = b'{"status":"resolved"}\n'
    source.write_bytes(payload)
    archive = source.with_name(source.name + ".gz")
    # Valid gzip header, invalid DEFLATE block type.
    archive.write_bytes(bytes.fromhex("1f8b08000000000000ff07") + bytes(8))
    archive_journals(tmp_path)
    assert not source.exists()
    assert gzip.decompress(archive.read_bytes()) == payload


def test_verified_gzip_hashes_every_stored_byte(tmp_path):
    import gzip
    import hashlib

    from secpo.crsecpo.eval_archive import verify_gzip_archive

    archive = tmp_path / "journal.gz"
    stored = gzip.compress(b"first") + gzip.compress(b"second") + bytes(37)
    archive.write_bytes(stored)
    digests = verify_gzip_archive(archive)
    assert digests.journal == hashlib.sha256(b"firstsecond").digest()
    assert digests.compressed == hashlib.sha256(stored).digest()
    assert digests.results is None


def test_gzip_size_limit_includes_the_trailer_and_keeps_a_tie(tmp_path):
    from secpo.crsecpo.sweep_storage import _gzip_fits
    import gzip

    data = tmp_path / "records.jsonl"
    data.write_bytes(b"ab" * 65537)
    archive = tmp_path / "records.jsonl.gz"
    assert _gzip_fits(data, archive, data.stat().st_size)
    size = archive.stat().st_size
    assert _gzip_fits(data, archive, size)
    assert gzip.decompress(archive.read_bytes()) == data.read_bytes()
    assert not _gzip_fits(data, archive, size - 1)


def test_eviction_preserves_local_run_until_every_mirrored_file_matches(tmp_path):
    from secpo.crsecpo.sweep_storage import evict_verified

    work, drive = tmp_path / "work", tmp_path / "drive"
    scope = work / "eval" / "base"
    scope.mkdir(parents=True)
    (work / "storage_finalized").touch()
    (scope / "results.jsonl").write_text("original")
    snapshots = scope / "results.jsonl.crsecpo-versions"
    snapshots.mkdir()
    (snapshots / "local-only").write_text("not mirrored")
    shutil.copytree(work, drive, ignore=shutil.ignore_patterns("*.crsecpo-versions"))
    (scope / "results.jsonl.exports.lock").touch()
    mirrored = drive / "eval" / "base" / "results.jsonl"
    mirrored.write_text("modified")
    with pytest.raises(ValueError, match="Drive copy is verified"):
        evict_verified(work, drive)
    assert work.is_dir()
    mirrored.write_text("original")
    evict_verified(work, drive)
    assert not work.exists()
    assert mirrored.read_text() == "original"


@pytest.mark.parametrize("link_directory", [False, True])
def test_eviction_requires_an_independent_mirror_copy(tmp_path, link_directory):
    from secpo.crsecpo.sweep_storage import evict_verified

    local, backup = tmp_path / "local", tmp_path / "backup"
    (local / "metrics").mkdir(parents=True)
    (local / "storage_finalized").touch()
    source = local / "metrics" / "summary.json"
    source.write_text("the only copy")
    backup.mkdir()
    (backup / "storage_finalized").touch()
    if link_directory:
        (backup / "metrics").symlink_to(source.parent, target_is_directory=True)
    else:
        (backup / "metrics").mkdir()
        (backup / "metrics" / source.name).symlink_to(source)
    with pytest.raises(ValueError, match="symlinked mirror|Drive copy is verified"):
        evict_verified(local, backup)
    assert source.read_text() == "the only copy"


def test_eviction_preserves_local_tree_on_walk_error(tmp_path, monkeypatch):
    import os
    from secpo.crsecpo.sweep_storage import evict_verified

    local, backup = tmp_path / "local", tmp_path / "backup"
    metrics = local / "metrics"
    metrics.mkdir(parents=True)
    (metrics / "results").touch()
    (local / "storage_finalized").touch()
    shutil.copytree(local, backup)
    scandir = os.scandir

    def interrupted(path):
        if str(path) == str(metrics.resolve()):
            raise PermissionError("unreadable local metrics")
        return scandir(path)

    monkeypatch.setattr(os, "scandir", interrupted)
    with pytest.raises(PermissionError, match="unreadable local metrics"):
        evict_verified(local, backup)
    assert (local / "storage_finalized").is_file() and (metrics / "results").is_file()


def _finalized_adapters(tmp_path):
    import hashlib
    import json

    from secpo.crsecpo.inference import ADAPTER_IDENTITY_VERSION, adapter_content_sha256

    (tmp_path / "storage_finalized").touch()
    config = []
    for arm in ("sft", "dpo", "crsecpo"):
        directory = tmp_path / "checkpoints" / arm
        _checkpoint(directory, 8)
        (directory / "adapter_config.json").write_text("{}")
        weights = directory / "adapter_model.safetensors"
        weights.write_text("final adapter")
        state = directory / "trainer_state.json"
        state.write_text(json.dumps({"global_step": 8}))
        digest = adapter_content_sha256(directory)
        protocol = tmp_path / "eval" / arm / "protocol.json"
        protocol.parent.mkdir(parents=True)
        protocol.write_text(json.dumps({"checkpoints": {arm: {"backend_identity": {
            "adapter": {"schema_version": ADAPTER_IDENTITY_VERSION, "adapter_sha256": digest},
            "training_complete": True, "trainer_state_sha256": hashlib.sha256(state.read_bytes()).hexdigest(),
        }}}}))
        config.append((directory, weights, digest))
    return config


def test_final_adapter_is_stable_and_checkpoint_cleanup_requires_evaluated_identity(tmp_path):
    from secpo.crsecpo.inference import adapter_content_sha256
    from secpo.crsecpo.sweep_storage import make_adapter_only

    config = _finalized_adapters(tmp_path)
    config[-1][1].write_text("broken final adapter")
    with pytest.raises(ValueError, match="Final adapter evidence does not match evaluation"):
        make_adapter_only(tmp_path)
    assert all((directory / "checkpoint-8").exists() for directory, _, _ in config)
    config[-1][1].write_text("final adapter")
    make_adapter_only(tmp_path)
    make_adapter_only(tmp_path)
    for directory, weights, digest in config:
        assert weights.is_file() and not (directory / "checkpoint-8").exists()
        assert adapter_content_sha256(directory) == digest


def test_verified_eviction_reads_only_retained_artifacts(tmp_path, monkeypatch):
    from secpo.crsecpo import sweep_storage as storage

    work, drive = tmp_path / "work", tmp_path / "drive"
    work.mkdir()
    _finalized_adapters(work)
    # Old identities cover the entire checkpoint tree and must retain their files.
    legacy = work / "eval" / "dpo" / "protocol.json"
    legacy.write_text(json.dumps({"checkpoints": {"dpo": {"backend_identity": {"schema_version": "legacy"}}}}))
    shutil.copytree(work, drive)
    original_digest = storage._digest
    def check_digest(path, *args):
        if "checkpoint-8" in path.parts and "dpo" not in path.parts:
            pytest.fail(f"Redundant checkpoint read: {path}")
        return original_digest(path, *args)
    monkeypatch.setattr(storage, "_digest", check_digest)
    modern = drive / "checkpoints" / "sft"
    (modern / "adapter_model.safetensors").write_text("broken")
    with pytest.raises(ValueError, match="Final adapter evidence"):
        storage.evict_verified(work, drive, adapter_only=True)
    assert work.exists() and (modern / "checkpoint-8").is_dir()
    (modern / "adapter_model.safetensors").write_text("final adapter")
    old_optimizer = drive / "checkpoints" / "dpo" / "checkpoint-8" / "optimizer.pt"
    original_optimizer = old_optimizer.read_bytes()
    old_optimizer.write_text("broken")
    with pytest.raises(ValueError, match="Drive copy is verified"):
        storage.evict_verified(work, drive, adapter_only=True)
    assert work.exists() and (modern / "checkpoint-8").is_dir()
    old_optimizer.write_bytes(original_optimizer)
    storage.evict_verified(work, drive, adapter_only=True)
    storage.evict_verified(work, drive, adapter_only=True)
    assert not work.exists() and old_optimizer.is_file() and not (modern / "checkpoint-8").exists()


def test_eviction_hashes_each_final_adapter_once_per_copy(tmp_path, monkeypatch):
    from collections import Counter
    import hashlib
    from pathlib import Path
    from secpo.crsecpo.sweep_storage import evict_verified

    work, drive = tmp_path / "work", tmp_path / "drive"
    work.mkdir()
    adapters = _finalized_adapters(work)
    shutil.copytree(work, drive)
    reads = Counter()
    original = hashlib.file_digest

    def count_reads(handle, *args, **kwargs):
        reads[Path(handle.name).resolve()] += 1
        return original(handle, *args, **kwargs)

    monkeypatch.setattr(hashlib, "file_digest", count_reads)
    weights = adapters[0][1]
    weights.write_bytes(b"X" * weights.stat().st_size)
    with pytest.raises(ValueError, match="Drive copy is verified"):
        evict_verified(work, drive, adapter_only=True)
    assert work.exists()
    weights.write_text("final adapter")
    reads.clear()
    evict_verified(work, drive, adapter_only=True)
    for directory, _, _ in adapters:
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            for root in (work, drive):
                assert reads[(root / directory.relative_to(work) / name).resolve()] == 1


def test_eviction_detects_mirror_replacement_after_authentication(tmp_path, monkeypatch):
    import os
    from secpo.crsecpo import sweep_storage as storage

    work, drive = tmp_path / "work", tmp_path / "drive"
    work.mkdir()
    _, weights, _ = _finalized_adapters(work)[0]
    shutil.copytree(work, drive)
    mirror = drive / weights.relative_to(work)
    original = storage._digest

    def replace_when_comparing_local(path):
        if path == weights:
            replacement = mirror.with_suffix(".tmp")
            replacement.write_bytes(b"X" * mirror.stat().st_size)
            os.replace(replacement, mirror)
        return original(path)

    monkeypatch.setattr(storage, "_digest", replace_when_comparing_local)
    with pytest.raises(ValueError, match="Drive adapter changed"):
        storage.evict_verified(work, drive, adapter_only=True)
    assert weights.is_file()
    assert (mirror.parent / "checkpoint-8").is_dir()


def test_resume_skips_torn_and_out_of_schedule_newer_states(tmp_path):
    good = _checkpoint(tmp_path, 4)
    broken = _checkpoint(tmp_path, 6)
    (broken / "trainer_state.json").write_text("{")
    past_end = _checkpoint(tmp_path, 8)
    (past_end / "trainer_state.json").write_text(json.dumps({"global_step": 8, "max_steps": 4}))
    assert complete_checkpoints(tmp_path) == [good]


def test_reference_archive_verifies_large_literals_in_bounded_chunks(tmp_path):
    import hashlib
    from secpo.crsecpo.eval_archive import reference_archive_sha256, write_reference_archive
    from secpo.crsecpo.json_io import logical_jsonl_sha256

    answer = "held-out answer " * 12
    (tmp_path / "results.jsonl").write_text(json.dumps({"answer": answer}) + "\n")
    journal = tmp_path / "judge_requests.jsonl"
    data = (json.dumps({"response": {"text": answer}, "other": "z" * 500000}) + "\n").encode()
    expected = hashlib.sha256(data).digest()
    journal.write_bytes(data)
    archive = journal.with_name(journal.name + ".refs.gz")
    assert write_reference_archive(journal, archive, expected)
    sizes = []
    assert reference_archive_sha256(archive, write=lambda chunk: sizes.append(len(chunk))) == expected
    assert sum(sizes) == len(data) and max(sizes) <= 65536
    journal.unlink()
    assert logical_jsonl_sha256(journal) == expected.hex()


def test_rewind_moves_local_and_backup_only_observations_out_of_active_steps(tmp_path):
    from secpo.crsecpo.sweep_storage import archive_superseded_steps
    arm, mirror = tmp_path / "work", tmp_path / "mirror"
    for root in (arm, mirror):
        for step in (1, 2):
            target = root / "validation" / f"step-{step:06}" / "old" / "results.jsonl"
            target.parent.mkdir(parents=True)
            target.write_text(f"grade {step}")
    stale = mirror / "losses/microbatches/step-000003.json"
    stale.parent.mkdir(parents=True)
    stale.write_text("old loss")
    archive_superseded_steps(arm, 1, mirror)
    archive_superseded_steps(arm, 1, mirror)
    for root in (arm, mirror):
        assert [p.name for p in (root / "validation").iterdir()] == ["step-000001"]
        saved, = root.glob("superseded-progress-*/validation/step-000002/old/results.jsonl")
        assert saved.read_text() == "grade 2"
    assert not stale.exists()
    saved, = mirror.glob("superseded-progress-*/losses/microbatches/step-000003.json")
    assert saved.read_text() == "old loss"


def test_lagging_chunks_survive_interrupted_final_archive_and_direct_archival(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from secpo.crsecpo import sweep_storage as storage
    from secpo.crsecpo.journal_backup import has_chunk_backup, publish_journal
    from secpo.crsecpo.json_io import read_jsonl_bytes

    work, mirror = tmp_path / "work", tmp_path / "drive"
    source = work / "pairs/train_teacher.jsonl"
    target = mirror / source.relative_to(work)
    source.parent.mkdir(parents=True)
    source.write_bytes(b'{"phase":1}\n')
    publish_journal(source, target)
    source.write_bytes(source.read_bytes() + b'{"phase":2}\n')
    payload = source.read_bytes()

    @contextmanager
    def fail_upload(path):
        if path == target.with_suffix(".jsonl.gz"):
            raise OSError("interrupted archive upload")
        with original_stage(path) as staged:
            yield staged

    original_stage = storage.stage_file
    with monkeypatch.context() as patch:
        patch.setattr(storage, "stage_file", fail_upload)
        with pytest.raises(OSError, match="interrupted archive upload"):
            archive_journals(work, mirror)
    assert source.read_bytes() == read_jsonl_bytes(target) == payload
    assert has_chunk_backup(target) and not target.exists()

    # A user can also finalize the Drive snapshot itself, including an abandoned flat copy.
    target.write_bytes(b"stale flat mirror")
    archive_journals(mirror)
    assert not has_chunk_backup(target) and not target.exists()
    assert target.with_suffix(".jsonl.gz").is_file() and read_jsonl_bytes(target) == payload
    archive_journals(work, mirror)
    assert read_jsonl_bytes(source) == read_jsonl_bytes(target) == payload


@pytest.mark.parametrize("stale_flat", [False, True])
def test_restore_retry_removes_obsolete_plain_gzip_hiding_new_reference_archive(tmp_path, stale_flat):
    import gzip
    import hashlib
    from secpo.crsecpo.eval_archive import write_reference_archive
    from secpo.crsecpo.journal_restore import restore_journals
    from secpo.crsecpo.json_io import read_jsonl_bytes

    mirror, local = tmp_path / "mirror", tmp_path / "local"
    src = mirror / "eval/base/generation_01.jsonl"
    src.parent.mkdir(parents=True)
    answer = "a long synthetic answer for an archive integrity check " * 20
    payload = (json.dumps({"response": {"text": answer}}) + "\n").encode()
    (src.parent / "results.jsonl").write_text(json.dumps({"answer": answer}) + "\n")
    src.write_bytes(payload)
    archive = src.with_suffix(".jsonl.refs.gz")
    assert write_reference_archive(src, archive, hashlib.sha256(payload).digest())
    src.unlink()
    shutil.copytree(mirror, local)
    dst = local / src.relative_to(mirror)
    stale = dst.with_suffix(".jsonl.gz")
    stale.write_bytes(gzip.compress(b"old"))
    if stale_flat:
        dst.write_bytes(b"old raw")
    restore_journals(mirror, local, retry=True)
    assert not stale.exists() and not dst.exists()
    assert read_jsonl_bytes(dst) == payload


@pytest.mark.parametrize("name", ["results.jsonl", "validation_answers.json"])
def test_stage_seven_restore_retry_retires_stale_flat_after_verifying_archive(tmp_path, name):
    import gzip
    from secpo.crsecpo.journal_restore import restore_journals
    from secpo.crsecpo.json_io import read_jsonl_bytes

    mirror, local = tmp_path / "mirror", tmp_path / "local"
    report = "eval/v0_42/sft/validation/step-000008/adapter"
    remote = mirror / report / (name + ".gz")
    remote.parent.mkdir(parents=True)
    latest = b'{"answer":"A painting."}\n'
    remote.write_bytes(gzip.compress(latest))
    shutil.copytree(mirror, local)
    stale = local / report / name
    stale.write_bytes(b"interrupted copy")
    copied = stale.with_name(name + ".gz")
    copied.write_bytes(gzip.compress(b"outdated archive"))
    with pytest.raises(ValueError, match="Could not verify restored archive"):
        restore_journals(mirror, local, retry=True)
    assert stale.read_bytes() == b"interrupted copy"

    shutil.copyfile(remote, copied)
    restore_journals(mirror, local, retry=True)
    assert not stale.exists()
    assert read_jsonl_bytes(stale) == latest


def test_restore_retry_skips_remote_lookups_for_current_archive(tmp_path, monkeypatch):
    import gzip
    from secpo.crsecpo import journal_restore

    mirror, local = tmp_path / "mirror", tmp_path / "local"
    archive = mirror / "eval/base/generation_01.jsonl.gz"
    archive.parent.mkdir(parents=True)
    archive.write_bytes(gzip.compress(b'{"answer":"kept"}\n'))
    shutil.copytree(mirror, local)
    monkeypatch.setattr(journal_restore, "journal_lock", lambda *_: pytest.fail("redundant mirror lookup"))
    journal_restore.restore_journals(mirror, local, retry=True)
    assert (local / archive.relative_to(mirror)).read_bytes() == archive.read_bytes()


def test_restore_reuses_matching_local_journal_and_still_checks_remote_blocks(tmp_path, monkeypatch):
    from secpo.crsecpo import journal_restore
    from secpo.crsecpo.journal_backup import manifest_path, publish_journal

    mirror, local = tmp_path / "mirror", tmp_path / "local"
    target = local / "pairs/train_teacher.jsonl"
    source = mirror / target.relative_to(local)
    target.parent.mkdir(parents=True)
    payload = b'{"answer":"committed"}\n'
    target.write_bytes(payload)
    publish_journal(target, source)
    original_inode = target.stat().st_ino
    with monkeypatch.context() as strict:
        strict.setattr(journal_restore, "stage_file", lambda *_: pytest.fail("redundant local copy"))
        journal_restore.restore_journals(mirror, local, retry=True)
        assert target.stat().st_ino == original_inode
        chunk, = manifest_path(source).parent.glob("*.chunk")
        chunk.write_bytes(b"x" * len(payload))
        with pytest.raises(ValueError, match="checksum mismatch"):
            journal_restore.restore_journals(mirror, local, retry=True)
        assert target.read_bytes() == payload
        chunk.write_bytes(payload)

    verify = journal_restore.copy_chunk_backup
    def change_local_during_verification(path, destination=None):
        if destination is None:
            target.write_bytes(b"x" * len(payload))
        return verify(path, destination)

    monkeypatch.setattr(journal_restore, "copy_chunk_backup", change_local_during_verification)
    journal_restore.restore_journals(mirror, local, retry=True)
    assert target.read_bytes() == payload


def test_active_mirror_restore_and_eviction_require_verified_chunks(tmp_path):
    from secpo.crsecpo.journal_backup import manifest_path, publish_journal
    from secpo.crsecpo.journal_restore import restore_journals
    from secpo.crsecpo.json_io import read_jsonl_bytes
    from secpo.crsecpo.sweep_storage import evict_verified

    work, mirror, restored = (tmp_path / name for name in ("run", "drive", "restored"))
    source = work / "checkpoints/sft.interrupted.abc/validation/step-000006/adapter/judge_requests.jsonl"
    target = mirror / source.relative_to(work)
    source.parent.mkdir(parents=True)
    payload = b'{"older_training":true}\n'
    source.write_bytes(payload)
    publish_journal(source, target)
    # The committed chunk checkpoint takes precedence over a flat rsync leftover.
    target.write_bytes(b"old")
    assert read_jsonl_bytes(target) == payload
    restore_journals(mirror, restored)
    assert (restored / source.relative_to(work)).read_bytes() == payload
    for root in (work, mirror):
        (root / "storage_finalized").touch()
    chunk, = manifest_path(target).parent.glob("*.chunk")
    chunk.write_bytes(b"x" * len(payload))
    with pytest.raises(ValueError, match="checksum mismatch"):
        evict_verified(work, mirror)
    assert source.read_bytes() == payload
    chunk.write_bytes(payload)
    evict_verified(work, mirror)
    assert not work.exists() and read_jsonl_bytes(target) == payload


def test_final_reference_archive_is_readable_if_interrupted_after_chunk_retirement(tmp_path, monkeypatch):
    import gzip
    import hashlib
    from secpo.crsecpo import sweep_storage as storage
    from secpo.crsecpo.journal_backup import publish_journal
    from secpo.crsecpo.json_io import read_jsonl_bytes

    work, mirror = tmp_path / "work", tmp_path / "drive"
    source = work / "eval/base/generation_00.jsonl"
    target = mirror / source.relative_to(work)
    source.parent.mkdir(parents=True)
    answer = "".join(hashlib.sha256(str(i).encode()).hexdigest() for i in range(120))
    (source.parent / "results.jsonl").write_text(json.dumps({"answer": answer}) + "\n")
    payload = (json.dumps({"response": {"text": answer, "answer_text": answer}}) + "\n").encode()
    source.write_bytes(payload)
    shutil.copytree(work, mirror)
    publish_journal(source, target)
    target.with_suffix(".jsonl.gz").write_bytes(gzip.compress(b"obsolete"))
    retire = storage.retire_chunk_backup
    def stop_after_retirement(path, expected):
        retire(path, expected)
        raise OSError("interrupted after retirement")

    monkeypatch.setattr(storage, "retire_chunk_backup", stop_after_retirement)
    with pytest.raises(OSError, match="interrupted after retirement"):
        archive_journals(work, mirror)
    assert target.with_suffix(".jsonl.refs.gz").is_file()
    assert read_jsonl_bytes(target) == source.read_bytes() == payload


def test_truncated_latest_drive_checkpoint_blocks_pruning_on_both_sides(tmp_path):
    work, drive = tmp_path / "work", tmp_path / "drive"
    for step in (2, 4, 6):
        _checkpoint(work, step)
    shutil.copytree(work, drive)
    latest = drive / "checkpoint-6" / "optimizer.pt"
    latest.write_bytes(latest.read_bytes()[:-12])
    assert [p.name for p in complete_checkpoints(drive)] == ["checkpoint-4", "checkpoint-2"]
    with pytest.raises(ValueError, match="have not been backed up"):
        prune_checkpoints(work, drive)
    for root in (work, drive):
        assert all((root / f"checkpoint-{step}").is_dir() for step in (2, 4, 6))


def test_interrupted_arm_archive_preserves_progress_and_will_not_move_a_resumable_backup(tmp_path):
    from secpo.crsecpo.sweep_storage import archive_interrupted_arm

    local = tmp_path / "local/checkpoints/sft"
    remote = tmp_path / "mirror/checkpoints/sft"
    _checkpoint(local, 1, complete=False)
    (local / "loss.json").write_text("local progress")
    shutil.copytree(local, remote)
    completed = _checkpoint(remote, 2)
    with pytest.raises(ValueError, match="resumable arm"):
        archive_interrupted_arm(local, remote)
    assert local.is_dir() and completed.is_dir()
    (completed / "rng_state.pth").unlink()
    archived = archive_interrupted_arm(local, remote)
    assert not local.exists() and not remote.exists()
    for root in (archived, remote.parent / archived.parent.name / "run"):
        assert (root / "loss.json").read_text() == "local progress"


@pytest.mark.parametrize("busy", ["checkpoints/.dpo.training.lock", "checkpoints/.E-DPO.training.lock",
                                  "eval/stage4.lock"])
def test_eviction_excludes_private_staging_and_refuses_active_writer(tmp_path, busy):
    import fcntl
    from secpo.crsecpo import mirror
    from secpo.crsecpo.sweep_storage import evict_verified

    if not shutil.which("rsync"):
        pytest.skip("Drive mirroring requires rsync")
    work, drive = tmp_path / "work", tmp_path / "drive"
    work.mkdir()
    _finalized_adapters(work)
    partial = work / "checkpoints/.crsecpo-final-aborted/adapter_model.safetensors"
    partial.parent.mkdir()
    partial.write_bytes(b"unpublished")
    guard = work / busy
    with guard.open("ab") as writer:
        fcntl.flock(writer.fileno(), fcntl.LOCK_EX)
        mirror.mirror("backup", work, drive)
        assert not (drive / busy).exists() and not (drive / partial.relative_to(work)).exists()
        with pytest.raises(ValueError, match="writer is active"):
            evict_verified(work, drive, adapter_only=True)
        assert partial.is_file() and (work / "checkpoints/dpo/checkpoint-8").is_dir()
    evict_verified(work, drive, adapter_only=True)
    assert not work.exists() and (drive / "checkpoints/dpo/adapter_model.safetensors").is_file()


@pytest.mark.parametrize("missing_local", [False, True])
def test_adapter_only_cleanup_with_no_local_copy_preserves_live_run(tmp_path, missing_local):
    import fcntl
    from secpo.crsecpo.sweep_storage import evict_verified, make_adapter_only

    _finalized_adapters(tmp_path)
    guard = tmp_path / "checkpoints/.sft.training.lock"
    def cleanup():
        if missing_local:
            evict_verified(tmp_path.parent / "missing", tmp_path, adapter_only=True)
        else:
            make_adapter_only(tmp_path)
    with guard.open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(ValueError, match="writer is active"):
            cleanup()
        assert (tmp_path / "checkpoints/sft/checkpoint-8").is_dir()
    cleanup()
    assert not (tmp_path / "checkpoints/sft/checkpoint-8").exists()


@pytest.mark.parametrize("change", ["local", "mirror", "new_file"])
def test_eviction_keeps_local_tree_if_ordinary_files_change_after_hash(tmp_path, monkeypatch, change):
    from secpo.crsecpo import sweep_storage as storage

    local, mirror = tmp_path / "work", tmp_path / "drive"
    local.mkdir()
    (local / "storage_finalized").touch()
    item = local / "record.json"
    item.write_text('{"v":1}')
    shutil.copytree(local, mirror)
    digest = storage._digest
    def after_hash(path):
        original = digest(path)
        if path == item:
            if change == "new_file":
                (local / "unmirrored.json").write_text("new data")
            else:
                target = item if change == "local" else mirror / item.name
                target.write_text('{"v":2}')
        return original
    monkeypatch.setattr(storage, "_digest", after_hash)
    with pytest.raises(ValueError, match="changed during eviction"):
        storage.evict_verified(local, mirror)
    assert item.exists()


@pytest.mark.parametrize("replacement", ["symlink", "directory"])
def test_eviction_keeps_local_log_if_drive_entry_becomes_nonregular(tmp_path, monkeypatch, replacement):
    from secpo.crsecpo import sweep_storage as storage

    local, drive = tmp_path / "work", tmp_path / "drive"
    local.mkdir()
    (local / "storage_finalized").touch()
    log = local / "progress.log"
    log.write_text("v0 complete")
    shutil.copytree(local, drive)
    remote = drive / log.name
    digest = storage._digest

    def replace_after_hash(path, *args):
        checksum = digest(path, *args)
        if path == log:
            remote.unlink()
            if replacement == "symlink":
                remote.symlink_to(log)
            else:
                remote.mkdir()
        return checksum

    monkeypatch.setattr(storage, "_digest", replace_after_hash)
    with pytest.raises((OSError, ValueError)):
        storage.evict_verified(local, drive)
    assert log.read_text() == "v0 complete"


@pytest.mark.parametrize("stabilizes", [True, False])
def test_eviction_retries_a_changing_drive_log_with_a_bounded_number_of_reads(tmp_path, monkeypatch, stabilizes):
    import hashlib
    import os
    from pathlib import Path
    from secpo.crsecpo.sweep_storage import evict_verified

    local, drive = tmp_path / "work", tmp_path / "drive"
    local.mkdir()
    (local / "storage_finalized").touch()
    (local / "progress.log").write_text("v0 complete")
    shutil.copytree(local, drive)
    remote = drive / "progress.log"
    file_digest = hashlib.file_digest
    reads = 0

    def refresh_on_read(handle, *args):
        nonlocal reads
        digest = file_digest(handle, *args)
        if Path(handle.name) == remote:
            reads += 1
            assert reads <= 3, "Drive log rechecks must stop while the file keeps changing"
            if reads < 3 or not stabilizes:
                stamp = reads * 1_000_000_000
                os.utime(remote, ns=(stamp, stamp))
        return digest

    monkeypatch.setattr(hashlib, "file_digest", refresh_on_read)
    if stabilizes:
        evict_verified(local, drive)
        assert not local.exists()
    else:
        with pytest.raises(ValueError, match="did not stabilize"):
            evict_verified(local, drive)
        assert (local / "progress.log").read_text() == "v0 complete"
    assert reads == 3
    assert remote.read_text() == "v0 complete"


def test_eviction_keeps_local_copy_if_verified_remote_chunk_changes(tmp_path, monkeypatch):
    from secpo.crsecpo import sweep_storage as storage
    from secpo.crsecpo.journal_backup import publish_journal, manifest_path

    local, drive = tmp_path / "local", tmp_path / "drive"
    source = local / "pairs/train_teacher.jsonl"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"first verified answer")
    for root in (local, drive):
        root.mkdir(exist_ok=True)
        (root / "storage_finalized").touch()
    remote = drive / source.relative_to(local)
    publish_journal(source, remote)
    copy = storage.copy_chunk_backup
    def damage_after_verification(path, **kwargs):
        checksum = copy(path, **kwargs)
        chunk, = manifest_path(remote).parent.glob("*.chunk")
        chunk.write_bytes(b"x" * chunk.stat().st_size)
        return checksum
    monkeypatch.setattr(storage, "copy_chunk_backup", damage_after_verification)
    with pytest.raises(ValueError, match="changed during eviction"):
        storage.evict_verified(local, drive)
    assert source.read_bytes() == b"first verified answer"


def test_archival_skips_private_and_interrupted_descendants(tmp_path, monkeypatch):
    from pathlib import Path
    from secpo.crsecpo import sweep_storage as storage

    scope = tmp_path / "checkpoints/sft/validation"
    scope.mkdir(parents=True)
    roots = [scope / name for name in (".stage", "sft.interrupted.1", "results.jsonl.crsecpo-versions")]
    for root in roots:
        root.mkdir()
        (root / "judge_requests.jsonl").write_text("private")
    scandir = storage.os.scandir
    def check(path):
        if not isinstance(path, int) and Path(path) in roots:
            pytest.fail(f"unexpected traversal into {path}")
        return scandir(path)
    monkeypatch.setattr(storage.os, "scandir", check)
    storage.archive_journals(tmp_path)
    for directory in roots:
        assert (directory / "judge_requests.jsonl").read_text() == "private"


def test_raw_journal_out_of_band_replacement_survives_archival(tmp_path, monkeypatch):
    from secpo.crsecpo import sweep_storage as storage

    journal = tmp_path / "pairs/train_journal.jsonl"
    journal.parent.mkdir()
    journal.write_bytes(b"old record\n")
    encode = storage._smallest_journal_archive
    def replace(path):
        result = encode(path)
        path.write_bytes(b"new record\n")
        return result
    monkeypatch.setattr(storage, "_smallest_journal_archive", replace)
    with pytest.raises(ValueError, match="changed during archival"):
        storage.archive_journals(tmp_path)
    assert journal.read_bytes() == b"new record\n"
