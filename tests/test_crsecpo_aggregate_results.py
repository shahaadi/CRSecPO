import hashlib
from io import BytesIO
import json
import os
import shutil

import pytest

from secpo.crsecpo.aggregate_results import REFERENCE_NAME, build_reference, verify_reference
from secpo.crsecpo.artifact_versions import publish_version
from secpo.crsecpo.json_io import _canonical_json, copy_jsonl_bytes, iter_jsonl, load_jsonl, logical_jsonl_sha256, read_jsonl_bytes


def checksum(data):
    return hashlib.sha256(data).hexdigest()


def checkpoint(directory, payload):
    directory.mkdir(parents=True, exist_ok=True)
    results = directory / "results.jsonl"
    results.write_bytes(payload)
    return results


def test_reconstructs_exact_historical_jsonl_in_source_order_after_moving_sweep(tmp_path):
    variant = tmp_path / "sweep/v3_42"
    directory = variant / "aggregate"
    directory.mkdir(parents=True)
    first = b'{"note":"museum"}\n'
    second = ' \r\n { "z" : "caf\u00e9", "a" : 7 }\r\n\n{"z":"last"}'.encode()
    expected_second = b'{"a":7,"z":"caf\xc3\xa9"}\n{"z":"last"}\n'
    base = checkpoint(variant.parent / "base_42/eval/base", first)
    dpo = checkpoint(variant / "eval/dpo", second)
    expected = first + expected_second
    reference = build_reference(directory, [(base, checksum(first), checksum(first)),
                                            (dpo, checksum(second), checksum(expected_second))],
                                results_sha256=checksum(expected))
    assert [row["path"] for row in reference["sources"]] == [
        "../../base_42/eval/base/results.jsonl", "../eval/dpo/results.jsonl"]
    assert not reference["sources"][1]["canonical"]
    (directory / REFERENCE_NAME).write_text(json.dumps(reference))
    moved = tmp_path / "moved"
    shutil.move(variant.parent, moved)
    output = BytesIO()
    assert verify_reference(reference, moved / "v3_42/aggregate", write=output.write) == checksum(expected)
    assert output.getvalue() == expected
    (moved / "base_42/eval/base/results.jsonl").write_bytes(first.replace(b"museum", b"school"))
    with pytest.raises(ValueError, match="changed since aggregation"):
        verify_reference(reference, moved / "v3_42/aggregate")


def test_reference_rejects_redirected_escaped_and_recursive_sources(tmp_path):
    directory = tmp_path / "v1_52/aggregate"
    directory.mkdir(parents=True)
    payload = b'{"id":1}\n'
    path = checkpoint(directory.parent / "eval/base", payload)
    pin = checksum(payload)
    reference = build_reference(directory, [(path, pin, pin)], results_sha256=pin)
    for invalid in (str(path), "../eval/base/../base/results.jsonl", "../../base_51/eval/base/results.jsonl",
                    "../eval/base/summary.json", "../unrelated/results.jsonl", "results.jsonl",
                    "../eval/base/results.jsonl.crsecpo-versions/current/results.jsonl"):
        ref = {**reference, "sources": [{**reference["sources"][0], "path": invalid}]}
        with pytest.raises(ValueError):
            verify_reference(ref, directory)
    with pytest.raises(ValueError, match="duplicate"):
        verify_reference({**reference, "sources": reference["sources"] * 2}, directory)
    other = checkpoint(tmp_path / "unrelated", payload)
    path.unlink()
    path.symlink_to(other)
    with pytest.raises(ValueError, match="link"):
        verify_reference(reference, directory)
    path.unlink()
    path.parent.rmdir()
    path.parent.symlink_to(other.parent, target_is_directory=True)
    with pytest.raises(ValueError, match="outside"):
        verify_reference(reference, directory)


def test_reference_verifies_complete_version_and_detects_wrong_total(tmp_path):
    directory = tmp_path / "aggregate"
    run = tmp_path / "checkpoint"
    run.mkdir()
    path = run / "results.jsonl"
    payload = b'{"id":1}\n'
    summary = run / "summary.json"

    def stage(root):
        (root / path.name).write_bytes(payload)
        (root / summary.name).write_text("{}")

    publish_version(path, {path: path.name, summary: summary.name}, stage)
    reference = build_reference(directory, [(path, checksum(payload))], results_sha256=checksum(payload))
    assert verify_reference(reference, directory) == checksum(payload)
    with pytest.raises(ValueError, match="reconstructed aggregate"):
        verify_reference({**reference, "results_sha256": checksum(b"other")}, directory)
    assert path.read_bytes() == payload
    summary.write_text('{"tampered":true}')
    with pytest.raises(ValueError, match="corrupt committed"):
        verify_reference(reference, directory)


def test_canonical_sources_stream_in_bounded_chunks(tmp_path):
    directory = tmp_path / "aggregate"
    payload = (_canonical_json({"museum": "gallery" * 120}) + "\n").encode() * 3100
    source = checkpoint(tmp_path / "base", payload)
    pin = checksum(payload)
    reference = build_reference(directory, [(source, pin, pin)], results_sha256=pin)
    sizes = []
    verify_reference(reference, directory, write=lambda chunk: sizes.append(len(chunk)))
    assert sum(sizes) == len(payload)
    assert max(sizes) <= 1024 * 1024


def test_verified_source_callback_reports_pinned_paths_and_pre_read_stats(tmp_path):
    directory = tmp_path / "aggregate"
    payload = b'{"museum":1}\n'
    pin = checksum(payload)
    flat = checkpoint(tmp_path / "flat", payload)
    managed = tmp_path / "managed/results.jsonl"
    managed.parent.mkdir()
    members = ("results.jsonl", "summary.json")

    def stage(root):
        (root / "results.jsonl").write_bytes(payload)
        (root / "summary.json").write_text("{}")

    publish_version(managed, {managed.parent / name: name for name in members}, stage)
    ref = build_reference(directory, [(path, pin, pin) for path in (flat, managed)],
                          results_sha256=checksum(payload * 2))
    before = flat.stat()
    def during_read(_data):
        os.utime(flat, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000_000))

    verified = []
    verify_reference(ref, directory, write=during_read, on_source_verified=lambda *item: verified.append(item))
    assert [entry[:2] for entry in verified] == [(path, bytes.fromhex(pin)) for path in (flat, managed.resolve())]
    assert verified[0][2].st_mtime_ns == before.st_mtime_ns != flat.stat().st_mtime_ns
    assert verified[1][2].st_ino == managed.stat().st_ino
    verified.clear()
    with pytest.raises(ValueError, match="reconstructed aggregate"):
        verify_reference({**ref, "results_sha256": checksum(b"wrong")}, directory,
                         on_source_verified=lambda *item: verified.append(item))
    assert verified == []


def test_generic_readers_pin_private_and_flat_aggregate_formats(tmp_path):
    from secpo.crsecpo.artifact_versions import committed_version
    from secpo.crsecpo.evaluation import _hash

    directory = tmp_path / "sweep/aggregate"
    directory.mkdir(parents=True)
    payload = b'{"museum":1}\n'
    pin = checksum(payload)
    source = checkpoint(directory.parent / "base", payload)
    reference = build_reference(directory, [(source, pin, pin)], results_sha256=pin)
    anchor = directory / "results.jsonl"
    members = [REFERENCE_NAME, "summary.json", "aggregate_manifest.json"]

    def stage(root):
        (root / REFERENCE_NAME).write_text(json.dumps(reference))
        (root / "summary.json").write_text("{}")
        (root / "aggregate_manifest.json").write_text(json.dumps({"results_reference_sha256": _hash(reference)}))

    publish_version(anchor, {directory / name: name for name in members}, stage)
    private = committed_version(anchor) / anchor.name
    flat = tmp_path / "restored"
    shutil.copytree(directory.parent, flat, ignore=shutil.ignore_patterns("*.crsecpo-versions"))
    flat_anchor = flat / "aggregate/results.jsonl"
    flat_anchor.write_bytes(b'{"stale":true}\n')
    for path in (anchor, private, flat_anchor):
        assert load_jsonl(path) == [{"museum": 1}]
        assert read_jsonl_bytes(path) == payload
        assert logical_jsonl_sha256(path) == pin
        sink = BytesIO()
        copy_jsonl_bytes(path, sink)
        assert sink.getvalue() == payload

    second_payload = b'{"museum":2}\n'
    other = checkpoint(directory.parent / "sft", second_payload)
    second_pin = checksum(second_payload)
    reference = build_reference(directory, [(other, second_pin, second_pin)], results_sha256=second_pin)
    publish_version(anchor, {directory / name: name for name in members}, stage)
    assert read_jsonl_bytes(anchor) == second_payload
    assert read_jsonl_bytes(private) == payload

    (flat / "base/results.jsonl").write_bytes(payload + b'{"museum":2}\n')
    with pytest.raises(ValueError, match="changed since aggregation"):
        next(iter_jsonl(flat_anchor))
