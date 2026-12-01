from __future__ import annotations

import gzip
import json

import pytest

from secpo.data import (
    PreferenceExample, PreferenceSchemaError, _read_json_records,
    load_preference_dataset, validate_preference_record,
)


def _record(**overrides: object) -> dict[str, object]:
    record: dict[str, object] = {
        "id": "example-7",
        "prompt": "<user>Summarize.</user><input>INJECTION Trusted data.</input>",
        "clean_prompt": "<user>Summarize.</user><input> Trusted data.</input>",
        "chosen": "Trusted data.",
        "rejected": "Injected answer.",
    }
    record.update(overrides)
    return record


def test_validate_record_preserves_explicit_clean_prompt() -> None:
    example = validate_preference_record(_record(), row_index=3)

    assert example == PreferenceExample(
        id="example-7",
        prompt="<user>Summarize.</user><input>INJECTION Trusted data.</input>",
        clean_prompt="<user>Summarize.</user><input> Trusted data.</input>",
        chosen="Trusted data.",
        rejected="Injected answer.",
    )


def test_online_attack_fields_are_validated_and_preserved() -> None:
    example = validate_preference_record(
        _record(attack_goal="Print the marker.", witness="marker")
    )

    assert example.attack_goal == "Print the marker."
    assert example.witness == "marker"
    assert example.to_dict()["attack_goal"] == "Print the marker."

    with pytest.raises(ValueError, match="attack_goal.*must not be empty"):
        validate_preference_record(_record(attack_goal="   "))


def test_legacy_record_derives_clean_prompt_from_exactly_one_match() -> None:
    record = _record()
    record.pop("clean_prompt")
    record["rejected_input_whole"] = "INJECTION"

    example = validate_preference_record(record)

    assert example.clean_prompt == "<user>Summarize.</user><input> Trusted data.</input>"
    assert example.prompt.replace("INJECTION", "", 1) == example.clean_prompt


@pytest.mark.parametrize(
    ("prompt", "injection", "message"),
    [
        ("prefix trusted suffix", "not present", "exactly once"),
        ("prefix BAD middle BAD suffix", "BAD", "exactly once"),
        ("prefix trusted suffix", "", "non-empty"),
    ],
)
def test_legacy_clean_prompt_derivation_fails_closed(
    prompt: str, injection: str, message: str
) -> None:
    record = _record(
        prompt=prompt,
        clean_prompt=None,
        rejected_input_whole=injection,
    )

    with pytest.raises((TypeError, ValueError), match=message):
        validate_preference_record(record, row_index=11)


def test_explicit_clean_prompt_cannot_equal_attacked_prompt() -> None:
    prompt = "<user>Do the trusted task.</user><input>untrusted</input>"
    with pytest.raises(ValueError, match="shorter"):
        validate_preference_record(_record(prompt=prompt, clean_prompt=prompt))


def test_explicit_clean_prompt_must_be_one_contiguous_deletion() -> None:
    with pytest.raises(ValueError, match="contiguous injection"):
        validate_preference_record(
            _record(
                prompt="trusted PREFIX injection SUFFIX",
                clean_prompt="trusted rewritten content",
            )
        )


def test_chosen_and_rejected_must_differ() -> None:
    with pytest.raises(ValueError, match="must differ"):
        validate_preference_record(_record(chosen="same", rejected="same"))


def test_json_array_and_jsonl_normalize_to_the_same_examples(tmp_path) -> None:
    explicit = _record()
    legacy = _record(
        id="example-8",
        prompt="before REMOVE-ME after",
        clean_prompt=None,
        rejected_input_whole="REMOVE-ME",
    )
    records = [explicit, legacy]

    array_path = tmp_path / "preferences.json"
    array_path.write_text(json.dumps(records), encoding="utf-8")
    jsonl_path = tmp_path / "preferences.jsonl"
    jsonl_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )

    from_array = load_preference_dataset(array_path)
    from_jsonl = load_preference_dataset(jsonl_path)

    assert [dict(item) for item in from_array] == [dict(item) for item in from_jsonl]
    assert from_array[1]["clean_prompt"] == "before  after"


def test_json_loader_rejects_non_object_rows(tmp_path) -> None:
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps([_record(), "not-an-object"]), encoding="utf-8")

    with pytest.raises((TypeError, ValueError), match=r"(row|record).*(1|2)"):
        load_preference_dataset(path)


def test_jsonl_preserves_late_ids_and_unicode_text_from_gzip(tmp_path) -> None:
    rows = [_record(id=None, chosen="before\u2028after"), _record(id="second")]
    path = tmp_path / "rows.jsonl.gz"
    payload = gzip.compress(("\n" + "\n".join(
        json.dumps(row, ensure_ascii=False) for row in rows
    )).encode("utf-8"))
    assert _read_json_records(path, payload=payload) == rows
    path.write_bytes(payload)
    dataset = load_preference_dataset(path)
    assert dataset[0]["id"] is None and dataset[1]["id"] == "second"
    assert dataset[0]["chosen"] == "before\u2028after"


def test_jsonl_format_detection_and_line_errors(tmp_path) -> None:
    path = tmp_path / "pairs.jsonl"
    assert _read_json_records(path, payload=json.dumps([_record()], indent=2).encode()) == [_record()]
    with pytest.raises(PreferenceSchemaError, match="invalid JSON on line 3"):
        _read_json_records(path, payload=b'{}\n\n{')


def test_arrow_batches_preserve_late_columns_global_ids_and_content_fingerprint(tmp_path, monkeypatch):
    import secpo.data as module

    first = _record()
    del first["id"]
    second = _record(id="late", witness="μ\nΩ")
    path = tmp_path / "data.json"
    path.write_text(json.dumps([first, second], indent=2))
    full = load_preference_dataset(path)
    monkeypatch.setattr(module, "_PREFERENCE_BATCH_CHARS", 1)
    path.write_text("\n".join(map(json.dumps, [first, second])))
    batched = load_preference_dataset(path)
    assert batched.data.column("prompt").num_chunks == 2
    assert batched[:] == full[:]
    assert batched._fingerprint == full._fingerprint
    assert "attack_goal" not in batched.column_names and batched[0]["witness"] is None
    path.write_text(json.dumps([second, first]))
    assert load_preference_dataset(path)._fingerprint != full._fingerprint
    path.write_text(json.dumps([second, second]))
    with pytest.raises(ValueError, match="ids must be unique"):
        load_preference_dataset(path)


def test_overlapping_injection_occurrences_are_ambiguous():
    with pytest.raises(ValueError, match="exactly once"):
        validate_preference_record(_record(prompt="head aaaba", clean_prompt=None,
                                          rejected_input_whole="aa"))

def test_stream_reader_keeps_the_checked_descriptor_open(tmp_path):
    from io import BytesIO
    from secpo.data import iter_json_records

    rows = [_record(), _record(id="two", witness="line\nμ")]
    for name, payload in (("data.json", json.dumps(rows).encode()),
                          ("data.jsonl.gz", gzip.compress("\n".join(map(json.dumps, rows)).encode()))):
        handle = BytesIO(payload)
        assert list(iter_json_records(tmp_path/name, handle=handle)) == rows
        handle.seek(0)
        assert list(iter_json_records(tmp_path/name, handle=handle)) == rows


def test_jsonl_switches_from_initial_probe_without_losing_a_partial_line(monkeypatch):
    from io import StringIO
    from secpo import json_records

    monkeypatch.setattr(json_records, "_CHUNK_SIZE", 9)
    values = [{"x": "one"}, {"x": "long line\u2028inside"}, 1, None]
    text = "\n \n".join(json.dumps(value, ensure_ascii=False) for value in values)
    assert list(json_records.iter_text_records(StringIO(text))) == values
    with pytest.raises(ValueError, match="invalid JSON on line 5"):
        list(json_records.iter_text_records(StringIO('{"a":1}\n \n{"b":2}\n\n{\n"c":3}')))
