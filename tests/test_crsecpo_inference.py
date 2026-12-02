"""Journal and optional HF integration tested without loading weights."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from secpo.crsecpo.inference import HFBackend, JournalBackend, ModelSpec, validate_response


def test_errors_checkpoint_and_retry_on_resume(tmp_path):
    path = tmp_path / "journal.jsonl"
    request = {"messages": [], "model": {"revision": "a" * 40}, "seed": 3}
    def failing(_):
        raise RuntimeError("interrupted")
    with pytest.raises(RuntimeError):
        JournalBackend(failing, path)(request)
    entry = json.loads(path.read_text())
    assert entry["status"] == "error" and entry["request"] == request
    recovered = JournalBackend(lambda _: {"text": "ok", "finish_reason": "stop"}, path)
    assert recovered(request)["text"] == "ok"
    entries = [json.loads(line) for line in path.read_text().splitlines()]
    assert [entry["status"] for entry in entries] == ["error", "ok"]
    assert [entry["attempt"] for entry in entries] == [1, 2]
    assert all(entry["elapsed_seconds"] >= 0 for entry in entries)
    assert entries[0] == entry
    def forbidden(_):
        raise AssertionError("successful request cannot resample")
    assert JournalBackend(forbidden, path)(request)["text"] == "ok"
    assert len(path.read_text().splitlines()) == 2


def test_invalid_unicode_results_do_not_block_valid_batch_neighbors(tmp_path):
    path = tmp_path / "journal.jsonl"
    requests = [{"seed": seed} for seed in range(3)]
    invalid = chr(0xD800)
    answer = {"text": "valid neighbor", "finish_reason": "stop"}
    replies = [{"text": invalid, "finish_reason": "stop"}, RuntimeError(invalid), answer]

    journal = JournalBackend(None, path)
    failures = journal.record_batch(requests, lambda _: replies)
    assert len(failures) == 2
    restored = JournalBackend(None, path)
    assert restored.completed(requests[2]) == answer
    assert all(restored.completed(request) is None for request in requests[:2])
    first, second, last = [json.loads(line) for line in path.read_text().split("\n") if line]
    assert first["error"] == "ValueError: backend response contains invalid Unicode"
    assert second["error"] == r"RuntimeError: \ud800"
    assert last["status"] == "ok"


def test_batch_recovery_budget_preserves_completed_splits(tmp_path):
    from secpo.crsecpo.inference import BatchEngineUnavailable, MAX_BATCH_SUBMISSIONS

    path = tmp_path / "journal.jsonl"
    requests = [{"seed": seed} for seed in range(256)]
    answer = {"text": "completed response", "finish_reason": "stop"}
    submitted = []

    def generate_many(batch):
        submitted.append(batch)
        if any(request["seed"] >= 128 for request in batch):
            raise RuntimeError("synthetic persistent backend failure")
        return [answer for _ in batch]

    journal = JournalBackend(None, path)
    with pytest.raises(BatchEngineUnavailable, match=f"reached {MAX_BATCH_SUBMISSIONS} engine submissions"):
        journal.record_batch(requests, generate_many)
    assert len(submitted) == MAX_BATCH_SUBMISSIONS
    restored = JournalBackend(None, path)
    assert all(restored.completed(request) == answer for request in requests[:128])
    assert all(restored.completed(request) is None for request in requests[128:])
    assert sum(restored.attempt_counts.values()) == sum(map(len, submitted))


@pytest.mark.parametrize("index_offsets", [False, True])
def test_journal_replay_preserves_first_success_with_duplicate_attempts(tmp_path, index_offsets):
    from secpo.crsecpo.prompts import digest

    path = tmp_path / "journal.jsonl"
    request = {"seed": 1}
    request_id = digest(request)
    common = {"request": request, "request_id": request_id}
    first = {"text": "first", "finish_reason": "stop"}
    rows = [dict(common, attempt=1, status="error", error="unavailable"),
            dict(common, attempt=2, status="ok", response=first),
            dict(common, attempt=3, status="ok", response={"text": "second", "finish_reason": "stop"}),
            dict(common, attempt=4, status="error", error="unavailable")]
    path.write_text("\n" + "\r\n\n".join(json.dumps(row) for row in rows) + "\n")
    before = path.read_bytes()
    journal = JournalBackend(lambda _: pytest.fail("must not resample"), path, index_offsets=index_offsets)
    assert journal.completed(request) == first
    assert journal(request) == first
    assert journal.attempt_counts[request_id] == 4
    assert path.read_bytes() == before


def test_stale_journal_instance_cannot_append_over_new_attempts(tmp_path):
    path = tmp_path / "journal.jsonl"
    request = {"seed": 1}
    answer = {"text": "first", "finish_reason": "stop"}
    first = JournalBackend(lambda _: answer, path)
    stale = JournalBackend(lambda _: {"text": "second", "finish_reason": "stop"}, path)
    assert first(request) == answer
    before = path.read_bytes()
    with pytest.raises(ValueError, match="journal changed after loading"):
        stale(request)
    assert path.read_bytes() == before
    assert JournalBackend(None, path).completed(request) == answer


def test_programmatic_journal_rejects_a_locked_hard_link(tmp_path):
    import fcntl
    import os

    path = tmp_path / "journal.jsonl"
    path.touch()
    alias = tmp_path / "alias.jsonl"
    os.link(path, alias)
    stale = JournalBackend(lambda _: {"text": "ok", "finish_reason": "stop"}, alias)
    with path.open("r+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(ValueError, match="another collector is using journal"):
            JournalBackend(None, alias)
        with pytest.raises(ValueError, match="another collector is using journal"):
            stale({"seed": 1})
    assert path.read_bytes() == b""


def test_journal_fails_closed_on_corrupted_request_hash(tmp_path):
    path = tmp_path / "journal.jsonl"
    path.write_text(json.dumps({"request_id": "bad", "request": {}, "status": "ok",
                                "response": {"text": "ok", "finish_reason": "stop"}}))
    with pytest.raises(ValueError, match="hash mismatch"):
        JournalBackend(lambda _: None, path)


@pytest.mark.parametrize("tail", [b'{"request_id":"unfinished",', b'{"request_id":"split \xe2\x82'])
@pytest.mark.parametrize("index_offsets", [False, True])
def test_torn_final_journal_write_preserves_bytes_and_replays_completed_calls(tmp_path, tail, index_offsets):
    path = tmp_path / "journal.jsonl"
    request = {"kind": "ordinary", "seed": 3}
    answer = {"text": "completed answer", "finish_reason": "stop"}
    JournalBackend(lambda _: answer, path)(request)
    committed = path.read_bytes()
    path.write_bytes(committed + tail)
    original = path.read_bytes()
    calls = []

    def backend(value):
        calls.append(value)
        return answer

    resumed = JournalBackend(backend, path, index_offsets=index_offsets)
    assert resumed(request) == answer and calls == []
    assert path.read_bytes() == committed
    backups = list(tmp_path.glob("journal.jsonl.interrupted-*"))
    assert len(backups) == 1 and backups[0].read_bytes() == original
    next_request = {"kind": "combined", "seed": 4}
    assert resumed(next_request) == answer and calls == [next_request]
    assert JournalBackend(lambda _: pytest.fail("resampled"), path)(next_request) == answer
    assert backups[0].read_bytes() == original


def test_complete_final_record_without_newline_is_replayed_not_discarded(tmp_path):
    path = tmp_path / "journal.jsonl"
    request = {"seed": 3}
    answer = {"text": "completed answer", "finish_reason": "stop"}
    JournalBackend(lambda _: answer, path)(request)
    original = path.read_bytes().removesuffix(b"\n")
    path.write_bytes(original)
    resumed = JournalBackend(lambda _: pytest.fail("resampled completed answer"), path)
    assert resumed(request) == answer
    assert path.read_bytes() == original + b"\n"
    assert next(tmp_path.glob("journal.jsonl.interrupted-*")).read_bytes() == original


@pytest.mark.parametrize("corruption", ["json", "utf8", "hash", "status", "attempt", "response", "final_hash"])
def test_tail_recovery_never_hides_corrupt_complete_records(tmp_path, corruption):
    path = tmp_path / "journal.jsonl"
    JournalBackend(lambda _: {"text": "ok", "finish_reason": "stop"}, path)({"seed": 3})
    row = json.loads(path.read_text())
    if corruption in {"hash", "final_hash"}:
        row["request_id"] = "bad"
    elif corruption == "status":
        row["status"] = "unknown"
    elif corruption == "attempt":
        row["attempt"] = 2
    elif corruption == "response":
        row["response"]["finish_reason"] = "unknown"
    complete = b'{invalid}\n' if corruption == "json" else b'\xff\n' if corruption == "utf8" else json.dumps(row).encode() + b"\n"
    original = complete[:-1] if corruption == "final_hash" else complete + b'{"unfinished":'
    path.write_bytes(original)
    with pytest.raises(ValueError):
        JournalBackend(lambda _: pytest.fail("called backend"), path)
    assert path.read_bytes() == original
    assert not list(tmp_path.glob("journal.jsonl.interrupted-*"))


@pytest.mark.parametrize("registered, payload", [
    (False, b"Project notes to keep"),
    (False, b'{"title":"unrelated and unfinished'),
    (False, b'{"request":"unrelated and unfinished'),
    (False, b'{"attempt":1,"request":'),
    (True, b'{"attempt":1,"request":garbage'),
    (True, b'{"attempt":1,,"request":'),
])
def test_unrecognized_tail_is_never_rewritten(tmp_path, registered, payload):
    from secpo.crsecpo.collection_exports import export_reservation_path

    journal = tmp_path / "journal.jsonl"
    journal.write_bytes(payload)
    if registered:
        export_reservation_path(journal).write_text('{"role":"journal"}')
    with pytest.raises(ValueError, match="unrecognized or corrupt final journal record"):
        JournalBackend(None, journal)
    assert journal.read_bytes() == payload
    assert not list(tmp_path.glob("*.interrupted-*"))
    assert export_reservation_path(journal).exists() == registered


def test_jsonl_attempt_recognizes_every_realistic_torn_boundary(tmp_path):
    from secpo.crsecpo.inference import _journal_tail_is_torn

    path = tmp_path / "requests.jsonl"
    backend = JournalBackend(lambda _: {"text": "aé🕊 \\ test", "finish_reason": "stop"}, path)
    backend({"nested": [True, False, None, -3, 1.0e-12, "control\x01"], "seed": 1})
    attempt = path.read_bytes().removesuffix(b"\n")
    for end in range(1, len(attempt)):
        tail = attempt[:end]
        with pytest.raises((ValueError, UnicodeError)) as captured:
            json.loads(tail.decode("utf-8"))
        assert _journal_tail_is_torn(tail, captured.value, known_journal=True), tail


def test_journal_rejects_replacement_during_snapshot_load(tmp_path, monkeypatch):
    from pathlib import Path

    journal = tmp_path / "journal.jsonl"
    JournalBackend(lambda _: {"text": "original", "finish_reason": "stop"}, journal)({"seed": 1})
    actual_open = Path.open

    def replace_after_open(path, mode="r", *args, **kwargs):
        handle = actual_open(path, mode, *args, **kwargs)
        if path == journal and mode == "rb":
            replacement = tmp_path / "replacement"
            replacement.write_bytes(handle.read())
            handle.seek(0)
            replacement.replace(journal)
        return handle

    monkeypatch.setattr(Path, "open", replace_after_open)
    with pytest.raises(ValueError, match="journal changed after loading"):
        JournalBackend(None, journal)


def test_cached_response_does_not_share_mutable_provenance(tmp_path):
    journal = JournalBackend(lambda _: {"text": "first", "finish_reason": "stop",
                                       "generated_token_ids": [1, 2]}, tmp_path / "journal.jsonl")
    request = {"seed": 1}
    journal(request)["generated_token_ids"].append(3)
    journal.completed(request)["generated_token_ids"].append(4)
    assert journal(request)["generated_token_ids"] == [1, 2]


@pytest.mark.parametrize("index_offsets", [False, True])
def test_compacted_retry_preserves_successes_and_owns_new_response(tmp_path, index_offsets):
    journal = JournalBackend(None, tmp_path / "answers.jsonl", index_offsets=index_offsets)
    requests = [{"seed": seed} for seed in range(2)]
    stopped = {"text": "done", "finish_reason": "stop", "generated_token_ids": [3]}
    partial = {"text": "part", "finish_reason": "length", "generated_token_ids": [4]}
    journal.record_batch(requests, lambda _: [stopped, partial])

    repaired = {"text": "repaired", "finish_reason": "stop", "generated_token_ids": [5]}
    def backend(request):
        assert request == requests[1]
        return repaired

    journal.fill_answers(requests, backend=backend, usable=lambda response: response["finish_reason"] == "stop")
    repaired["generated_token_ids"].append(6)
    replay = JournalBackend(None, journal.path)
    assert journal.completed(requests[0]) == replay.completed(requests[0]) == stopped
    assert journal.completed(requests[1]) == replay.completed(requests[1])
    assert replay.completed(requests[1])["generated_token_ids"] == [5]
    assert list(replay.attempt_counts.values()) == [1, 1]
    from secpo.crsecpo.response_history import iter_response_attempts
    history = list(iter_response_attempts(journal.path))
    assert [(r["request"]["seed"], r["attempt"], r["response"]["text"]) for r in history] == [
        (0, 1, "done"), (1, 1, "part"), (1, 2, "repaired"),
    ]


def test_indexed_journal_rejects_same_length_edit_during_replay(tmp_path):
    import os

    path = tmp_path / "shared.jsonl"
    request = {"seed": 1}
    journal = JournalBackend(lambda _: {"text": "first", "finish_reason": "stop"}, path, index_offsets=True)
    journal(request)
    stat = path.stat()
    path.write_bytes(path.read_bytes().replace(b"first", b"alter"))
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    with pytest.raises(ValueError, match="journal contents changed"):
        journal.completed(request)


def test_repair_detects_same_size_source_edit_before_replacing_journal(tmp_path, monkeypatch):
    import os
    from secpo.crsecpo import inference

    path = tmp_path / "backup"
    answer = {"text": "first", "finish_reason": "stop"}
    JournalBackend(lambda _: answer, path)({"seed": 1})
    original = path.read_bytes() + b'{"attempt":2,"request":'
    path.write_bytes(original)
    edited = original.replace(b"first", b"other", 1)
    real_write = inference._stage_repaired_journal

    def edit_while_staging(*args):
        stat = path.stat()
        path.write_bytes(edited)
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        real_write(*args)

    with monkeypatch.context() as patch:
        patch.setattr(inference, "_stage_repaired_journal", edit_while_staging)
        with pytest.raises(ValueError, match="journal contents changed after loading"):
            JournalBackend(None, path)
    assert path.read_bytes() == edited
    assert not list(tmp_path.glob("backup.interrupted-*"))

    path.write_bytes(original)
    alias = tmp_path / "source-alias"
    os.link(path, alias)
    assert JournalBackend(None, path).completed({"seed": 1}) == answer
    backup = next(tmp_path.glob("backup.interrupted-*"))
    alias.write_bytes(edited)
    assert backup.read_bytes() == original


def test_first_interrupted_record_and_interrupted_recovery_can_resume(tmp_path, monkeypatch):
    from secpo.crsecpo import inference
    from secpo.crsecpo.collection_exports import export_reservation_path
    path = tmp_path / "journal.jsonl"
    original = b'{"attempt":1,"request_id":"unfinished'
    path.write_bytes(original)
    export_reservation_path(path).write_text('{"role":"journal"}')
    writer = inference._stage_repaired_journal
    monkeypatch.setattr(inference, "_stage_repaired_journal", lambda *a: (_ for _ in ()).throw(OSError("interrupted repair")))
    with pytest.raises(OSError, match="interrupted repair"):
        JournalBackend(lambda _: None, path)
    assert path.read_bytes() == original
    monkeypatch.setattr(inference, "_stage_repaired_journal", writer)
    resumed = JournalBackend(lambda _: {"text": "ok", "finish_reason": "stop"}, path)
    assert resumed({"seed": 1})["text"] == "ok"
    assert next(tmp_path.glob("journal.jsonl.interrupted-*")).read_bytes() == original


@pytest.mark.parametrize("response", [{"text": "x"}, {"text": 1, "finish_reason": "stop"},
    {"text": "x", "finish_reason": "unknown"}])
def test_backend_must_expose_truncation(response):
    with pytest.raises(ValueError):
        validate_response(response)


def test_optional_hf_backend_uses_only_pinned_local_frozen_weights(monkeypatch):
    calls = []
    class Model:
        peft_config = None
        def to(self, device):
            calls.append(("device", device))
            return self
        def eval(self):
            calls.append(("eval",))
        def requires_grad_(self, enabled):
            calls.append(("grad", enabled))
    class Loader:
        @classmethod
        def from_pretrained(cls, identifier, **kwargs):
            calls.append((cls.__name__, identifier, kwargs))
            return Model() if cls.__name__ == "ModelLoader" else SimpleNamespace(
                apply_chat_template=lambda *args, **kwargs: "native prompt")
    class ModelLoader(Loader):
        pass
    class TokenizerLoader(Loader):
        pass
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoModelForCausalLM=ModelLoader, AutoTokenizer=TokenizerLoader))
    spec = ModelSpec("llama", "a" * 40, "tokenizer", "b" * 40)
    backend = HFBackend(spec)
    assert backend.spec == spec
    model_load = [call for call in calls if call[0] == "ModelLoader"][0]
    tokenizer_load = [call for call in calls if call[0] == "TokenizerLoader"][0]
    assert model_load[2]["revision"] == "a" * 40
    assert tokenizer_load[2]["revision"] == "b" * 40
    assert model_load[2]["local_files_only"] is True
    assert tokenizer_load[2]["local_files_only"] is True
    assert model_load[2]["trust_remote_code"] is False
    assert ("grad", False) in calls and ("eval",) in calls


def test_optional_hf_rejects_adapter_directory_before_loading(tmp_path, monkeypatch):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}")
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoModelForCausalLM=object, AutoTokenizer=object))
    spec = ModelSpec(str(adapter), "a" * 40, "llama", "b" * 40)
    with pytest.raises(ValueError, match="not an adapter"):
        HFBackend(spec)


def test_missing_native_chat_template_fails_before_weights(monkeypatch):
    def no_template(*args, **kwargs):
        raise ValueError("native chat template missing")
    tokenizer = SimpleNamespace(apply_chat_template=no_template)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: tokenizer),
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=lambda *a, **k: pytest.fail("loaded weights"))))
    with pytest.raises(ValueError, match="native chat template missing"):
        HFBackend(ModelSpec("llama", "a" * 40, "llama", "a" * 40))


@pytest.mark.parametrize("generated,finish,text,answer", [
    ([10, 7], "stop", "answer<|eot_id|>", "answer"),
    ([10, 10], "length", "answeranswer", "answeranswer"),
])
def test_hf_native_continuation_tokens_and_explicit_truncation(monkeypatch, generated, finish, text, answer):
    from contextlib import nullcontext
    from secpo.crsecpo.inference import GenerationConfig, make_request
    class Tensor:
        def __init__(self, tokens):
            self.tokens = tokens
            self.shape = (1, len(tokens))
        def to(self, _):
            return self
        def __getitem__(self, key):
            return Tensor(self.tokens[key[1]])
        def tolist(self):
            return self.tokens
    class Tokenizer:
        eos_token_id = 9
        pad_token_id = None
        def apply_chat_template(self, messages, **kwargs):
            return "native-prompt"
        def __call__(self, text, **kwargs):
            assert text == "native-prompt" and kwargs["add_special_tokens"] is False
            return {"input_ids": Tensor([1, 2, 3]), "attention_mask": Tensor([1, 1, 1])}
        def decode(self, tokens, **kwargs):
            assert kwargs["skip_special_tokens"] is False
            return "".join({10: "answer", 7: "<|eot_id|>"}[token] for token in tokens)
    class Model:
        device = "cpu"
        config = SimpleNamespace(max_position_embeddings=8)
        generation_config = SimpleNamespace(eos_token_id=[7, 9])
        def generate(self, **kwargs):
            assert kwargs["eos_token_id"] == [7, 9]
            assert kwargs["do_sample"] is False
            return Tensor([1, 2, 3] + generated)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(inference_mode=nullcontext))
    seeds = []
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(set_seed=seeds.append))
    spec = ModelSpec("llama", "a" * 40, "llama", "b" * 40)
    backend = object.__new__(HFBackend)
    backend.spec, backend.tokenizer, backend.model = spec, Tokenizer(), Model()
    request = make_request([{"role": "user", "content": "hello"}], tokenizer=backend.tokenizer,
                           model_spec=spec, config=GenerationConfig(2, 0, 1), seed=4, kind="ordinary")
    response = backend(request)
    assert response["finish_reason"] == finish
    assert response["text"] == text and response["answer_text"] == answer
    assert response["generated_token_ids"] == generated
    assert seeds == [4]
    request["max_new_tokens"] = 6
    with pytest.raises(ValueError, match="input truncation is forbidden"):
        backend(request)


def test_adapter_digest_changes_request_and_requires_matching_identity(tmp_path):
    from secpo.crsecpo.inference import AdapterBackend, adapter_content_sha256
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}")
    weights = adapter / "adapter_model.safetensors"
    weights.write_bytes(b"weights1")
    original = adapter_content_sha256(adapter)
    weights.write_bytes(b"weights2")
    assert adapter_content_sha256(adapter) != original
    backend = object.__new__(AdapterBackend)
    backend.fingerprint = {"schema_version": "crsecpo-local-adapter-v1", "adapter_sha256": original}
    with pytest.raises(ValueError, match="adapter identity"):
        backend._validate_backend_identity({})
    backend._validate_backend_identity({"backend_identity": backend.fingerprint})


def test_tiny_real_local_hf_adapter_generation(tmp_path, monkeypatch):
    """Construct random tiny weights locally; test genuine PEFT generation on CPU."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    peft = pytest.importorskip("peft")
    tokenizers = pytest.importorskip("tokenizers")
    from secpo.crsecpo.inference import (AdapterBackend, GenerationConfig, adapter_content_sha256,
                                        make_request)
    from secpo.crsecpo.prompts import digest
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    torch.manual_seed(7)
    base_dir = tmp_path / ("a" * 40)
    tokenizer_dir = tmp_path / ("b" * 40)
    vocab = {token: i for i, token in enumerate([
        "<pad>", "<bos>", "<eos>", "<|eot_id|>", "<unk>", "hello", "assistant", "user", "system"])}
    tokenizer_core = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer_core.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=tokenizer_core,
        bos_token="<bos>", eos_token="<|eot_id|>", unk_token="<unk>", pad_token="<pad>",
        additional_special_tokens=["<|eot_id|>"])
    tokenizer.chat_template = "{{ bos_token }} {% for m in messages %}{{m['role']}} {{m['content']}} {{eos_token}} {% endfor %}{% if add_generation_prompt %}assistant {% endif %}"
    tokenizer.save_pretrained(tokenizer_dir)
    config = transformers.LlamaConfig(vocab_size=len(vocab), hidden_size=16,
        intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
        num_key_value_heads=2, max_position_embeddings=128, bos_token_id=1,
        eos_token_id=3, pad_token_id=0)
    model = transformers.LlamaForCausalLM(config)
    model.generation_config.forced_eos_token_id = 3
    model.save_pretrained(base_dir)
    model = transformers.LlamaForCausalLM.from_pretrained(base_dir, local_files_only=True)
    lora = peft.get_peft_model(model, peft.LoraConfig(task_type="CAUSAL_LM", r=2,
        lora_alpha=4, target_modules=["q_proj", "v_proj"]))
    adapter_dir = tmp_path / "adapter"
    lora.save_pretrained(adapter_dir)
    spec = ModelSpec(str(base_dir), "a" * 40, str(tokenizer_dir), "b" * 40)
    backend = AdapterBackend(spec, adapter_dir, expected_adapter_sha256=adapter_content_sha256(adapter_dir))
    request = make_request([{"role": "user", "content": "hello"}], tokenizer=backend.tokenizer,
        model_spec=spec, config=GenerationConfig(4, 0, 1), seed=11, kind="evaluation",
        backend_identity=backend.fingerprint)
    response = backend(request)
    assert response["finish_reason"] == "stop"
    assert response["generated_token_ids"][-1] == 3
    assert response["text"].endswith("<|eot_id|>")
    assert response["backend_identity"] == backend.fingerprint
    assert all(not parameter.requires_grad for parameter in backend.model.parameters())
    altered = dict(request, backend_identity={"adapter_sha256": "0" * 64})
    assert digest(altered) != digest(request)
    with pytest.raises(ValueError, match="adapter identity"):
        backend(altered)
    with pytest.raises(ValueError, match="adapter identity"):
        backend({key: value for key, value in request.items() if key != "backend_identity"})


    from safetensors.torch import load_file, save_file
    weights = adapter_dir / "adapter_model.safetensors"
    tensors = load_file(weights)
    del tensors[next(key for key in tensors if "lora_A" in key)]
    save_file(tensors, weights)
    with pytest.raises(ValueError, match="missing trained parameters"):
        AdapterBackend(spec, adapter_dir)


def test_streamed_jsonl_validates_late_records_and_preserves_unicode(tmp_path):
    import gzip
    from secpo.crsecpo.json_io import iter_jsonl

    path = tmp_path / "shared.jsonl"
    payload = '{"text": "first\u2028line"}\r\n\n'.encode() + b'{"bad":}\n'
    with gzip.open(path.with_suffix(".jsonl.gz"), "wb") as handle:
        handle.write(payload)
    records = iter_jsonl(path)
    assert next(records) == {"text": "first\u2028line"}
    with pytest.raises(ValueError, match=r"shared.jsonl:3: invalid JSONL"):
        next(records)
    with pytest.raises(ValueError, match="no rows"):
        list(iter_jsonl(path, payload=b" \r\n\t"))
    with pytest.raises(ValueError, match="could not read input JSONL"):
        list(iter_jsonl(path, payload=b'{"x":"\xff"}'))


def test_large_reference_archive_spills_and_verifies_before_yield(tmp_path, monkeypatch):
    import gzip
    import hashlib
    import tempfile

    from secpo.crsecpo import eval_archive
    from secpo.crsecpo.json_io import iter_jsonl

    answer = "The museum opens at nine. " * 8
    (tmp_path / "results.jsonl").write_text(json.dumps({"answer": answer}) + "\n")
    journal = tmp_path / "judge_requests.jsonl"
    row = {"response": {"text": answer}, "note": "gallery " * 400}
    journal.write_text((json.dumps(row) + "\n") * 550)
    archived = tmp_path / "judge_requests.jsonl.refs.gz"
    assert eval_archive.write_reference_archive(journal, archived, hashlib.sha256(journal.read_bytes()).digest())
    journal.unlink()

    files = []
    original = tempfile.TemporaryFile
    def track_file(*args, **kwargs):
        handle = original(*args, **kwargs)
        files.append(handle)
        return handle
    monkeypatch.setattr(tempfile, "TemporaryFile", track_file)
    rows = iter_jsonl(journal)
    assert next(rows) == row and len(files) == 1
    rows.close()
    assert files[0].closed

    encoded = bytearray(gzip.decompress(archived.read_bytes()))
    encoded[len(eval_archive._MAGIC) + 32] ^= 1  # Corrupt the expected digest of the reconstructed journal.
    archived.write_bytes(gzip.compress(encoded))
    with pytest.raises(ValueError, match="does not match its hash"):
        next(iter_jsonl(journal))
    assert all(f.closed for f in files)


def test_snapshot_projection_preserves_first_success_and_checks_other_attempts(tmp_path):
    from secpo.crsecpo.json_io import atomic_write_jsonl
    from secpo.crsecpo.prompts import digest

    path = tmp_path / "generation.jsonl"
    first, unused = {"sample_id": "gallery"}, {"sample_id": "unused"}
    rows = []
    for attempt, text in enumerate((None, "original", "later"), 1):
        row = {"request": first, "request_id": digest(first), "attempt": attempt}
        if text is None:
            row.update(status="error", error="retry")
        else:
            row.update(status="ok", response={"text": text, "finish_reason": "stop", "generated_token_ids": [300]})
        rows.append(row)
    rows.append({"request": unused, "request_id": digest(unused), "attempt": 1, "status": "ok",
                 "response": {"text": "unused", "finish_reason": "stop"}})
    atomic_write_jsonl(rows, path)
    projected = []

    def retain(key, response):
        projected.append((key, response["text"]))
        return response["text"] if key == digest(first) else None

    replay = JournalBackend(None, path, project_loaded_response=retain)
    assert projected == [(digest(first), "original"), (digest(unused), "unused")]
    assert replay.entries[digest(first)] == {"status": "ok", "response": "original"}
    assert replay.attempt_counts[digest(first)] == 3
    rows[-1]["request_id"] = "0" * 64
    atomic_write_jsonl(rows, path)
    with pytest.raises(ValueError, match="request hash mismatch"):
        JournalBackend(None, path, project_loaded_response=retain)
def test_eval_pool_reuses_only_unchanged_native_tokenizer(tmp_path, monkeypatch):
    import os
    import sys
    from types import SimpleNamespace
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast
    from secpo.crsecpo import inference

    revision = "a" * 40
    root = tmp_path / revision
    root.mkdir()
    template = "{{ messages[0]['content'] }}{{ eos_token }}"
    original = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0, "END": 1})),
                                       unk_token="[UNK]", eos_token="END", chat_template=template)
    original.save_pretrained(root)
    (root / "config.json").write_text('{"model_type":"llama"}')
    spec = inference.ModelSpec(str(root), revision, str(root), revision)
    load = inference.load_pinned_tokenizer
    local_snapshot = inference.VLLMBackend._local_snapshot

    class Engine:
        _local_snapshot = staticmethod(local_snapshot)

        def __init__(self, spec, **kwargs):
            self.spec, self.tokenizer, self.identity = spec, load(spec), {}

    monkeypatch.setattr(inference, "VLLMBackend", Engine)
    monkeypatch.setitem(sys.modules, "vllm.lora.request", SimpleNamespace(LoRARequest=lambda *args: args))
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text('{"r": 8}')
    (adapter / "adapter_model.safetensors").write_bytes(b"fixture")
    pool = inference.VLLMEvalAdapterPool()
    pool.adapter(spec, adapter, dtype="bfloat16", max_model_len=128, gpu_memory_utilization=.5)
    live = pool.engine.tokenizer
    fresh = load(spec)
    messages = [{"role": "user", "content": "hello"}]
    assert pool.replay_tokenizer(spec) is live
    assert inference.render_messages(live, messages) == inference.render_messages(fresh, messages)
    assert live.backend_tokenizer.__getstate__() == fresh.backend_tokenizer.__getstate__()
    pool.engine.tokenizer = fresh
    assert pool.replay_tokenizer(spec) is not fresh
    pool.engine.tokenizer = live
    saved_template = live.chat_template
    live.chat_template += "changed"
    assert pool.replay_tokenizer(spec).chat_template == template
    live.chat_template = saved_template
    assert pool.replay_tokenizer(spec) is live
    template_file = root / "chat_template.jinja"
    timestamp = template_file.stat()
    edited = template.replace("eos_token", "bos_token")
    template_file.write_text(edited)
    os.utime(template_file, ns=(timestamp.st_atime_ns, timestamp.st_mtime_ns))
    assert pool.replay_tokenizer(spec).chat_template == edited


@pytest.mark.parametrize("normalized", [True, False])
def test_streamed_grading_snapshots_mutable_requests_and_replays_duplicates(tmp_path, normalized):
    from copy import deepcopy
    from secpo.crsecpo.evaluation import _journaled_responses
    from secpo.crsecpo.inference import JournalBackend

    content = "Describe the gallery. " * 100
    request = {"messages": [{"role": "user", "content": content}], "rendered_prompt": content}
    if not normalized:
        request["extra"] = {10: ("first", "second"), 2: 3}
    previous = deepcopy(request)
    calls = []

    class Judge:
        def iter_completed(self, batch):
            assert len(batch) == 1
            request["messages"][0]["content"] = "Changed after dispatch."
            assert batch[0] == json.loads(json.dumps(previous))
            if normalized:
                assert batch[0]["rendered_prompt"] is content
            calls.append(batch[0])
            yield 0, {"text": "saved", "finish_reason": "stop"}

    journal = JournalBackend(Judge(), tmp_path / "judge.jsonl")
    expected = [{"text": "saved", "finish_reason": "stop"}] * 2

    def grade(inputs):
        return _journaled_responses(journal, iter(inputs), batch_size=1, stream=True, normalized=normalized)

    assert grade([request, request]) == expected
    assert grade([previous, previous]) == expected and len(calls) == 1
    entry = json.loads(journal.path.read_bytes())
    assert entry["request"] == calls[0]

@pytest.mark.parametrize("mode", ["single", "batch", "stream"])
def test_backend_mutation_preserves_recorded_identity(tmp_path, mode):
    from secpo.crsecpo.prompts import digest

    original = {"messages": [{"role": "user", "content": "gallery"}]}
    def respond(request):
        request["messages"][0]["content"] = "modified inside backend"
        return {"text": "ok", "finish_reason": "stop"}
    journal = JournalBackend(respond, tmp_path / "journal.jsonl", index_offsets=True)
    if mode == "single":
        journal(original)
    elif mode == "batch":
        journal.record_batch([original], lambda rows: [respond(row) for row in rows])
    else:
        journal.record_stream([original], lambda rows: ((i, respond(row)) for i, row in enumerate(rows)), flush_size=1)
    assert original["messages"][0]["content"] == "gallery"
    assert JournalBackend(None, journal.path).completed_id(digest(original))["text"] == "ok"


def test_repair_preserves_legacy_record_bytes_and_index_offsets(tmp_path):
    path = tmp_path / "journal.jsonl"
    journal = JournalBackend(lambda _: {"text": "ok", "finish_reason": "stop"}, path)
    for i in range(3):
        journal({"item": i})
    prefix = b"\n".join(json.dumps(json.loads(line)).encode() + b"\n" for line in path.read_bytes().splitlines())
    path.write_bytes(prefix + b'{"attempt":2')
    repaired = JournalBackend(None, path, index_offsets=True)
    assert path.read_bytes() == prefix
    assert [repaired.completed({"item": i})["text"] for i in range(3)] == ["ok"] * 3


def test_adapter_recheck_reuses_verified_bytes_and_detects_same_size_edits(tmp_path, monkeypatch):
    import hashlib
    import os
    from secpo.crsecpo.inference import _bind_adapter_to_base, adapter_content_sha256

    (tmp_path / "adapter_config.json").write_text('{"r": 2}')
    weights = tmp_path / "adapter_model.safetensors"
    weights.write_bytes(b"original")
    spec = ModelSpec("org/model", "a" * 40, "org/model", "a" * 40)
    expected = adapter_content_sha256(tmp_path)
    reads = []
    original = hashlib.file_digest

    def count(handle, algorithm):
        reads.append(Path(handle.name).name)
        return original(handle, algorithm)

    monkeypatch.setattr(hashlib, "file_digest", count)
    _, initial, _, verify = _bind_adapter_to_base(spec, tmp_path, expected_adapter_sha256=expected)
    verify()
    assert initial == expected and reads == ["adapter_config.json", weights.name]
    old = weights.stat()
    weights.write_bytes(b"modified")
    os.utime(weights, ns=(old.st_atime_ns, old.st_mtime_ns))
    with pytest.raises(ValueError, match="adapter contents changed"):
        verify()
    assert reads == ["adapter_config.json", weights.name, weights.name]


@pytest.mark.parametrize("indexed", [False, True])
def test_replay_and_append_reject_hidden_edits_but_accept_an_unchanged_link(tmp_path, indexed):
    import os

    path = tmp_path / "journal.jsonl"
    backend = JournalBackend(lambda _: {"text": "first", "finish_reason": "stop"}, path, index_offsets=indexed)
    backend({"seed": 1})
    original = path.read_bytes()
    os.link(path, tmp_path / "alias")
    assert backend.completed({"seed": 1})["text"] == "first"
    info = path.stat()
    altered = original.replace(b'"text":"first"', b'"text":"other"')
    assert altered != original
    path.write_bytes(altered)
    os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
    with pytest.raises(ValueError, match="journal contents changed"):
        backend.completed({"seed": 1})
    with pytest.raises(ValueError, match="journal contents changed"):
        backend({"seed": 2})
    assert path.read_bytes() == altered


def test_indexed_publication_reuses_reader_and_returns_independent_objects(tmp_path, monkeypatch):
    from pathlib import Path
    from secpo.crsecpo.prompts import digest

    path = tmp_path / "records.jsonl"
    journal = JournalBackend(lambda _: {"text": "ok", "finish_reason": "stop",
                                        "generated_token_ids": [1]}, path, index_offsets=True)
    requests = [{"seed": i} for i in range(4)]
    for request in requests:
        journal(request)
    original_open = Path.open
    opens = []

    def count_reads(self, mode="r", *args, **kwargs):
        if self == path and mode == "rb":
            opens.append(self)
        return original_open(self, mode, *args, **kwargs)

    with journal.publication_snapshot() as verify:
        with monkeypatch.context() as m:
            m.setattr(Path, "open", count_reads)
            for request in requests:
                journal.completed_id(digest(request))["generated_token_ids"].append(2)
                assert journal(request)["generated_token_ids"] == [1]
            assert not opens
        verify()


def test_identical_retries_share_payload_and_survive_archive(tmp_path):
    import gzip
    from secpo.crsecpo.response_history import iter_response_attempts

    path = tmp_path / "generation_abcdef.jsonl"
    response = {"text": "one distinct returned text", "finish_reason": "length"}
    journal = JournalBackend(None, path, index_offsets=True)
    journal.fill_answers([{"seed": 7}], backend=lambda _: response, usable=lambda _: False)
    raw = path.read_bytes()
    assert raw.count(response["text"].encode()) == 1
    path.with_name(path.name + ".gz").write_bytes(gzip.compress(raw))
    path.unlink()
    attempts = list(iter_response_attempts(path))
    assert [row["attempt"] for row in attempts] == [1, 2, 3]
    assert all(row["response"] == response and row["elapsed_seconds"] >= 0 for row in attempts)
