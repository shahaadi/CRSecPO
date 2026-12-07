import errno
import gzip
import hashlib
import json
import lzma
import os
import tarfile

import pytest

from secpo.crsecpo import sweep_archive
from secpo.crsecpo.inference import ADAPTER_IDENTITY_VERSION, adapter_content_sha256


def _put(path, data=b"{}\n"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


@pytest.fixture
def seed(tmp_path):
    root = tmp_path / "sweeps"
    shared = None
    for label in ("base", "v0", "v1", "v2", "v3", "v4"):
        run = root / f"{label}_42"
        for name in ("storage_finalized", "run_complete", "split_identity.json"):
            _put(run / name)
        for arm in (("base",) if label == "base" else ("sft", "dpo", "crsecpo")):
            for name in ("results.jsonl", "summary.json", "protocol.json"):
                _put(run / "eval" / arm / name)
            if label != "base":
                adapter = run / "checkpoints" / arm
                for name in ("adapter_model.safetensors", "trainer_state.json", "training_manifest.json",
                             "tokenizer_config.json", "adapter_config.json"):
                    _put(adapter / name)
                state = _put(adapter / "trainer_state.json", b'{"global_step":1}')
                identity = {"adapter": {"schema_version": ADAPTER_IDENTITY_VERSION,
                                        "adapter_sha256": adapter_content_sha256(adapter)},
                            "training_complete": True, "trainer_state_sha256": hashlib.sha256(state.read_bytes()).hexdigest()}
                (run / "eval" / arm / "protocol.json").write_text(json.dumps({"checkpoints": {arm: {"backend_identity": identity}}}))
                if shared is None:
                    shared = _put(adapter / "tokenizer.json", b'{"vocabulary":"fixture"}')
                else:
                    os.link(shared, adapter / "tokenizer.json")
        if label == "base":
            _put(run / "sweep_complete")
            continue
        for name in ("results.jsonl", "summary.json", "aggregate_manifest.json"):
            _put(run / "aggregate" / name)
        for split in ("train", "validation"):
            for kind in ("pairs", "outcomes"):
                _put(run / "pairs" / f"{split}_{kind}.jsonl")
        _put(run / "frozen_train/train_pairs.jsonl")
        _put(run / "frozen_train/selection_audit.jsonl")
        _put(run / "frozen_train/selection_manifest.json")
    unrelated = root / "v0_99"
    _put(unrelated / "omitted.txt")
    return root


def test_export_works_with_standard_tar_and_independent_files(seed, tmp_path):
    _put(seed / "v3_42/retained.bin", b"fixture" * 160000)
    folder = seed / "v0_42/eval/sft"
    # Managed local publications have directory and file links.
    data = folder / "results.jsonl"
    (folder / "history/first").mkdir(parents=True)
    data.rename(folder / "history/first/results.jsonl")
    (folder / "history/current").symlink_to("first", target_is_directory=True)
    data.symlink_to("history/current/results.jsonl")
    output = tmp_path / "seed.tar.xz"
    assert sweep_archive.pack_sweep(seed, 42, output) == output
    extracted = tmp_path / "restored"
    with tarfile.open(output, mode="r:xz") as archive:
        members = archive.getmembers()
        tokenizers = [index for index, item in enumerate(members) if item.name.endswith("/tokenizer.json")]
        assert len(tokenizers) == 15 and max(tokenizers) - min(tokenizers) == 14
        assert all(members[i].type == tarfile.REGTYPE for i in tokenizers)
        archive.extractall(extracted, filter="data")
    assert {p.name for p in extracted.iterdir()} == {f"{name}_42" for name in ("base", "v0", "v1", "v2", "v3", "v4")}
    for run in extracted.iterdir():
        for source in (seed / run.name).rglob("*"):
            dest = extracted / source.relative_to(seed)
            if source.is_symlink():
                assert dest.is_symlink() and os.readlink(dest) == os.readlink(source)
            elif source.is_file():
                assert dest.read_bytes() == source.read_bytes()
            else:
                assert dest.is_dir()
    one, two, *_ = sorted(extracted.glob("*/checkpoints/*/tokenizer.json"))
    assert not one.samefile(two)
    one.write_bytes(b"edited")
    assert two.read_bytes() == b'{"vocabulary":"fixture"}' and data.is_file()


@pytest.mark.parametrize("damage", [None, "inputs_missing", "inputs_corrupt", "results", "pointer", "header"])
def test_export_verifies_cross_file_validation_dependencies(seed, tmp_path, monkeypatch, damage):
    from secpo.crsecpo.eval_archive import write_reference_archive
    from secpo.crsecpo.json_io import read_jsonl_bytes

    folder = seed / "v0_42/checkpoints/sft/validation/step-000001/adapter"
    target = "Describe the texture of the ceramic vessel in the museum collection. " * 3
    dictionary = json.dumps({"jobs": [["label", target]], "rubric": "museum"}).encode()
    checksum = hashlib.sha256(dictionary).digest()
    inputs = _put(folder.parents[1] / f"inputs-{checksum.hex()}.json.gz", gzip.compress(dictionary))
    results = _put(folder / "results.jsonl", b'{"answer":"ceramic"}\n')
    payload = json.dumps({"request": {"messages": [{"content": target}]}}).encode() + b"\n"
    for name in ("generation_00.jsonl", "generation_ab.jsonl"):
        journal = _put(folder / name, payload)
        archive = journal.with_suffix(".jsonl.refs.gz")
        assert write_reference_archive(journal, archive, hashlib.sha256(payload).digest(),
                                       inputs=(checksum, {target: 0}))
        journal.unlink()
    _put(results.with_suffix(".jsonl.gz"), gzip.compress(results.read_bytes()))
    results.unlink()
    output = tmp_path / "verified.tar.xz"
    if damage == "inputs_missing":
        inputs.unlink()
    elif damage == "inputs_corrupt":
        inputs.write_bytes(gzip.compress(b"wrong"))
    elif damage == "results":
        results.with_suffix(".jsonl.gz").write_bytes(gzip.compress(b"{}\n"))
    elif damage == "pointer":
        _put(folder / "validation_answers.json", json.dumps({"inputs_sha256": checksum.hex(),
                                                              "payload_sha256": "invalid"}).encode())
    elif damage == "header":
        archive.write_bytes(gzip.compress(b"CRSECPO-EVAL-REFS-2\n" + b"x" * 48))
    if damage:
        with pytest.raises(ValueError):
            sweep_archive.pack_sweep(seed, 42, output)
        assert not output.exists()
        return

    # Both journals share the dictionary and decode without a snapshot file.
    reads, opener = [], gzip.open
    def counted(path, *args):
        if path == inputs or path == results.with_suffix(".jsonl.gz"):
            reads.append(path)
        return opener(path, *args)
    monkeypatch.setattr(gzip, "open", counted)
    sweep_archive.pack_sweep(seed, 42, output)
    assert sorted(reads) == sorted([inputs, results.with_suffix(".jsonl.gz")])
    restored = tmp_path / "restore"
    with tarfile.open(output, "r:xz") as packed:
        packed.extractall(restored, filter="data")
    assert read_jsonl_bytes(restored / journal.relative_to(seed)) == payload


@pytest.mark.parametrize("missing", ["base_42/sweep_complete", "v1_42/checkpoints/dpo/adapter_model.safetensors",
                                    "v1_42/checkpoints/sft/tokenizer.json", "v4_42/aggregate/results.jsonl",
                                    "v1_42/frozen_train/selection_audit.jsonl"])
def test_incomplete_seed_keeps_source_and_no_archive(seed, tmp_path, missing):
    (seed / missing).unlink()
    output = tmp_path / "incomplete.tar.xz"
    with pytest.raises(ValueError, match="Missing"):
        sweep_archive.pack_sweep(seed, 42, output)
    assert not output.exists() and (seed / "base_42/run_complete").is_file()


def test_rejects_final_adapter_that_differs_from_evaluation(seed, tmp_path):
    weights = seed / "v1_42/checkpoints/sft/adapter_model.safetensors"
    weights.write_bytes(b"bad")
    with pytest.raises(ValueError, match="adapter evidence"):
        sweep_archive.pack_sweep(seed, 42, tmp_path / "stale.tar.xz")
    assert weights.read_bytes() == b"bad" and not (tmp_path / "stale.tar.xz").exists()


def test_rejects_escaping_links_and_output_aliases(seed, tmp_path):
    output = tmp_path / "seed.tar.xz"
    alias = tmp_path / "alias"
    alias.symlink_to(seed / "base_42", target_is_directory=True)
    with pytest.raises(ValueError, match="outside"):
        sweep_archive.pack_sweep(seed, 42, alias / "export.tar.xz")
    output.symlink_to(seed / "base_42/sweep_complete")
    with pytest.raises(ValueError, match="new archive"):
        sweep_archive.pack_sweep(seed, 42, output)
    assert output.is_symlink()
    output.unlink()
    link = seed / "v1_42/escape"
    link.symlink_to("../v0_99")
    with pytest.raises(ValueError, match="leaves the selected seed"):
        sweep_archive.pack_sweep(seed, 42, output)
    assert not output.exists()
    link.unlink()
    link.symlink_to("missing")
    with pytest.raises((FileNotFoundError, ValueError)):
        sweep_archive.pack_sweep(seed, 42, output)
    assert not output.exists()


@pytest.mark.parametrize("failure", ["crc", "changed", "concurrent"])
def test_failed_verification_and_concurrent_export_do_not_overwrite(seed, tmp_path, monkeypatch, failure):
    output = tmp_path / "seed.tar.xz"
    write = sweep_archive._write_archive
    def interleave(staged, *args):
        hashes = write(staged, *args)
        if failure == "crc":
            with staged.open("r+b") as handle:
                handle.truncate(staged.stat().st_size - 4)
        elif failure == "changed":
            (seed / "v1_42/split_identity.json").write_text("changed")
        else:
            output.write_bytes(b"prior writer")
        return hashes
    monkeypatch.setattr(sweep_archive, "_write_archive", interleave)
    with pytest.raises((EOFError, lzma.LZMAError, ValueError, FileExistsError)):
        sweep_archive.pack_sweep(seed, 42, output)
    if failure == "concurrent":
        assert output.read_bytes() == b"prior writer"
    else:
        assert not output.exists()
    assert not list(tmp_path.glob(".crsecpo-pack-*"))


def test_mount_without_atomic_publication_leaves_no_partial_output(seed, tmp_path, monkeypatch):
    def no_links(*args, **kwargs):
        raise OSError(errno.ENOTSUP, "not supported")
    monkeypatch.setattr(os, "link", no_links)
    output = tmp_path / "seed.tar.xz"
    with pytest.raises(OSError, match="Choose a local output"):
        sweep_archive.pack_sweep(seed, 42, output)
    assert not output.exists()


@pytest.mark.parametrize("scope", ["eval/base", "checkpoints/sft/validation/step-2/adapter"])
@pytest.mark.parametrize("damage", ["dictionary", "encoded"])
def test_pack_verifies_answer_only_journals_and_their_dictionary(seed, tmp_path, scope, damage):
    from secpo.crsecpo.eval_archive import write_reference_archive

    directory = seed / "base_42" / scope
    answer = "A clay vessel sits beside the museum display. " * 5
    result = _put(directory / "results.jsonl", (json.dumps({"answer": answer}) + "\n").encode())
    payload = (json.dumps({"response": {"text": answer}}) + "\n").encode()
    journal = _put(directory / "generation_00.jsonl", payload)
    archive = journal.with_suffix(".jsonl.refs.gz")
    assert write_reference_archive(journal, archive, hashlib.sha256(payload).digest())
    journal.unlink()
    if damage == "dictionary":
        result.write_text('{"answer":"new"}\n')
    else:
        archive.write_bytes(gzip.compress(gzip.decompress(archive.read_bytes()) + b"Z"))
    output = tmp_path / "export.tar.xz"
    with pytest.raises(ValueError):
        sweep_archive.pack_sweep(seed, 42, output)
    assert archive.exists() and not output.exists()


def test_pack_checks_deferred_inputs_without_any_reference_journal(seed, tmp_path):
    from secpo.crsecpo.json_io import _canonical_json

    batch = {"inputs_sha256": "00" * 32}
    batch["payload_sha256"] = hashlib.sha256(_canonical_json(batch).encode()).hexdigest()
    directory = seed / "v2_42/checkpoints/dpo/validation/step-7/adapter"
    _put(directory / "validation_answers.json.gz", gzip.compress(json.dumps(batch).encode()))
    with pytest.raises(ValueError, match="shared validation inputs"):
        sweep_archive.pack_sweep(seed, 42, tmp_path / "absent-input.tar.xz")


def test_export_includes_optional_seed_outputs_and_rolls_back_if_a_run_appears(seed, tmp_path, monkeypatch):
    model = _put(seed / "v0_controls_42/checkpoints/v1/checkpoint-2/optimizer.pt", b"current")
    edpo = _put(seed / "v0_controls_42/checkpoints/E-DPO/adapter_model.safetensors", b"edpo")
    edpo_report = _put(seed / "v0_controls_42/eval/E-DPO/summary.json")
    historical = _put(seed / "v2_controls_42/checkpoints/v1/checkpoint-2/optimizer.pt", b"retained")
    report = _put(seed / "checkpoint_validation_42/eval/v0_42/sft/validation/step-000002/metrics.json")
    unrelated = _put(seed / "checkpoint_validation_99/item")
    output = tmp_path / "seed.tar.xz"
    sweep_archive.pack_sweep(seed, 42, output)
    with tarfile.open(output, "r:xz") as archive:
        for path in (model, edpo, edpo_report, historical, report):
            assert archive.extractfile(path.relative_to(seed).as_posix()).read() == path.read_bytes()
        assert unrelated.relative_to(seed).as_posix() not in archive.getnames()

    import shutil
    shutil.rmtree(seed / "checkpoint_validation_42")
    write = sweep_archive._write_archive

    def archive_with_new_run(*args):
        result = write(*args)
        _put(report)
        return result

    monkeypatch.setattr(sweep_archive, "_write_archive", archive_with_new_run)
    with pytest.raises(ValueError, match="changed"):
        sweep_archive.pack_sweep(seed, 42, tmp_path / "changed.tar.xz")
