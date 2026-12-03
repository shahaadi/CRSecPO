import json
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from secpo.crsecpo.training import ComparisonCollator
from test_crsecpo_training import row


def test_validation_fingerprint_matches_serialized_adapter_bytes(monkeypatch):
    import hashlib
    from secpo.crsecpo import validation

    tensors = {
        "transposed": torch.arange(15, dtype=torch.bfloat16).reshape(3, 5).T,
        "float": torch.tensor([-0.0, 1.5], dtype=torch.float32),
        "empty": torch.empty(0, 2),
    }
    expected = hashlib.sha256()
    for name, tensor in sorted(tensors.items()):
        expected.update(name.encode() + b"\0")
        expected.update(tensor.contiguous().view(torch.uint8).numpy().tobytes())
    monkeypatch.setattr(validation, "get_peft_model_state_dict", lambda _: tensors)
    policy = validation.ValidationPolicy(SimpleNamespace(device=torch.device("cpu")), None, None)
    assert policy.fingerprint["validation_adapter_sha256"] == expected.hexdigest()


def test_token_cache_reuses_exact_tensors_between_collators(tmp_path, monkeypatch):
    import hashlib
    import tokenizers
    import transformers
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    class CountingTokenizer(PreTrainedTokenizerFast):
        calls = 0
        def __call__(self, *args, **kwargs):
            self.calls += 1
            return super().__call__(*args, **kwargs)

    def tokenizer():
        engine = Tokenizer(models.WordLevel({"<pad>": 0, "<unk>": 1}, unk_token="<unk>"))
        engine.pre_tokenizer = pre_tokenizers.Whitespace()
        return CountingTokenizer(tokenizer_object=engine, pad_token="<pad>", unk_token="<unk>")

    feature = row()
    monkeypatch.delenv("CRSECPO_TOKEN_CACHE", raising=False)
    baseline = ComparisonCollator(tokenizer(), 10000, method="crsecpo")([feature])
    monkeypatch.setenv("CRSECPO_TOKEN_CACHE", str(tmp_path / "tokens.sqlite"))
    first = tokenizer()
    collator = ComparisonCollator(first, 10000, method="crsecpo")
    legacy = (f"{type(first).__module__}.{type(first).__qualname__}:"
              f"{transformers.__version__}:{tokenizers.__version__}:add_special_tokens=False:"
              + first.backend_tokenizer.to_str())
    assert collator._disk_tokens.namespace == hashlib.sha256(legacy.encode()).digest()
    calculated = collator([feature])
    assert first.calls > 0
    second = tokenizer()
    candidate = ComparisonCollator(second, 10000, method="crsecpo")([feature])
    assert second.calls == 0
    assert all(torch.equal(baseline[key], candidate[key]) and torch.equal(calculated[key], candidate[key])
               for key in candidate)


def test_token_cache_reads_new_and_preexisting_encodings_across_connections(tmp_path):
    from array import array
    import hashlib
    from secpo.crsecpo.token_cache import TokenCache

    tokenizer = SimpleNamespace(backend_tokenizer=SimpleNamespace(to_str=lambda: "test-vocab"))
    path = tmp_path / "tokens.sqlite"
    writer = TokenCache(tokenizer, path)
    old_ids = array("I", [128000, 0, 100003])
    old_key = hashlib.sha256(writer.namespace + b"old").digest()
    writer.connection.execute("INSERT INTO tokens VALUES (?, ?)", (old_key, old_ids))
    writer.connection.commit()
    expected = {"old": old_ids, "empty": [], "long": [0, 65535, 128009, 2**32 - 1] * 100}
    for text in ("empty", "long"):
        assert list(writer.encode(text, expected.__getitem__)) == expected[text]
    assert writer.connection.execute(
        "SELECT length(ids) FROM tokens WHERE length(key) = 33"
    ).fetchone()[0] < len(expected["long"]) * old_ids.itemsize
    writer.connection.close()
    reader = TokenCache(tokenizer, path)
    try:
        for text, tokens in expected.items():
            assert list(reader.encode(text, lambda _: pytest.fail("unexpected tokenization"))) == list(tokens)
    finally:
        reader.connection.close()


def test_resident_vllm_uses_one_engine_and_distinct_adapter_ids(tmp_path, monkeypatch):
    from secpo.crsecpo import inference

    engines = []

    def fake_engine(spec, **opts):
        engine = SimpleNamespace(llm=object(), identity={"engine": "vllm", "sampling_defaults": {}},
                                 opts=opts)
        engines.append(engine)
        return engine

    monkeypatch.setattr(inference, "VLLMBackend", fake_engine)
    lora = ModuleType("vllm.lora.request")
    lora.LoRARequest = lambda name, slot, path: SimpleNamespace(name=name, slot=slot, path=path)
    monkeypatch.setitem(sys.modules, lora.__name__, lora)
    pool = inference.VLLMEvalAdapterPool()
    spec = inference.ModelSpec("base", "a" * 40, "base", "a" * 40)
    opts = {"dtype": "bfloat16", "max_model_len": 2048, "gpu_memory_utilization": .8}
    paths = [tmp_path / name for name in ("a", "b")]
    for i, path in enumerate(paths):
        path.mkdir()
        (path / "adapter_config.json").write_text(json.dumps({"r": 16}))
        (path / "adapter_model.safetensors").write_text(str(i))
    first = pool.adapter(spec, paths[0], **opts)
    second = pool.adapter(spec, paths[1], **opts)
    repair = pool.adapter(spec, paths[0], **opts)
    assert len(engines) == 1 and first.llm is second.llm is repair.llm
    assert first._lora_request.slot == repair._lora_request.slot != second._lora_request.slot
    assert first.identity == repair.identity != second.identity
    assert engines[0].identity == {"engine": "vllm", "sampling_defaults": {}}
    with pytest.raises(ValueError, match="different vLLM options"):
        pool.adapter(spec, paths[1], **(opts | {"max_model_len": 4096}))


def test_eval_worker_keeps_one_pool_between_local_commands(monkeypatch):
    import threading
    import time
    from secpo.crsecpo import eval_worker, evaluation

    calls = []

    def fake_eval(args, *, engine_pool, emit):
        calls.append((args, engine_pool))
        emit("fixture summary")
        return 0 if args[-1] == "ok" else 7

    monkeypatch.setattr(evaluation, "main", fake_eval)
    import tempfile
    with tempfile.TemporaryDirectory(dir="/tmp") as short:
        import socket
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
            try:
                probe.bind(short + "/probe.sock")
            except PermissionError:
                pytest.skip("local socket binding is blocked in this execution environment")
        path = short + "/eval.sock"
        worker = threading.Thread(target=eval_worker.serve, args=(path,), daemon=True)
        worker.start()
        from pathlib import Path
        for _ in range(60):
            if Path(path).is_socket():
                break
            time.sleep(.02)
        assert eval_worker.submit(path, ["ok"]) == 0
        assert eval_worker.submit(path, ["failed"]) == 7
        assert eval_worker.submit(path, ["--shutdown-worker"]) == 0
        worker.join(timeout=2)
        assert not worker.is_alive()
    assert [args for args, _ in calls] == [["safety", "ok"], ["safety", "failed"]]
    assert calls[0][1] is calls[1][1]


def test_repair_worker_separates_status_from_model_output_and_stops_at_eof(monkeypatch, capsys):
    from io import StringIO
    from secpo.crsecpo import eval_worker, evaluation

    calls = []

    def evaluate(args, *, engine_pool, emit):
        assert engine_pool is None
        calls.append(args)
        print("framework progress")
        if args[-1] == "bad":
            raise ValueError("fixture repair failure")
        emit("published")
        return 0

    monkeypatch.setattr(evaluation, "main", evaluate)
    statuses = StringIO()
    eval_worker.serve_repairs(StringIO('["sft"]\n["bad"]\nmalformed\n["crsecpo"]\n'), statuses)
    assert statuses.getvalue() == "0\n1\n1\n0\n"
    assert calls == [["safety", "sft"], ["safety", "bad"], ["safety", "crsecpo"]]
    out, err = capsys.readouterr()
    assert out.count("framework progress") == 3
    assert "ValueError: fixture repair failure" in out
    assert "JSONDecodeError" in err


@pytest.mark.parametrize(("command", "status"), [(["ok"], 0), (["failed"], 7), (["--shutdown-worker"], 0),
                                                 (["incomplete"], None)])
def test_eval_worker_reads_reply_after_fast_peer_close(monkeypatch, command, status):
    import errno
    import socket
    from secpo.crsecpo import eval_worker

    client, peer = socket.socketpair()

    class ConnectedClient(socket.socket):
        def connect(self, path):
            pass  # The anonymous pair is already connected.

        def shutdown(self, how):
            assert how == socket.SHUT_WR
            with peer.makefile("rb") as incoming:
                assert json.loads(incoming.readline()) == command
            if status is not None:
                peer.sendall(json.dumps({"status": status}).encode() + b"\n")
            peer.close()
            # macOS can report ENOTCONN even with the response buffered locally.
            raise OSError(errno.ENOTCONN, "peer already closed")

    with client, peer, ConnectedClient(fileno=client.detach()) as connected:
        monkeypatch.setattr(eval_worker, "socket", SimpleNamespace(
            socket=lambda *_: connected, AF_UNIX=socket.AF_UNIX, SOCK_STREAM=socket.SOCK_STREAM,
            SHUT_WR=socket.SHUT_WR))
        if status is None:
            with pytest.raises(RuntimeError, match="closed without a status"):
                eval_worker.submit("fixture", command, timeout=2)
        else:
            assert eval_worker.submit("fixture", command, timeout=2) == status



def test_local_worker_forwards_failures_and_preserves_the_shared_pool():
    from secpo.crsecpo.eval_worker import _run_command

    pool, messages = object(), []

    def main(args, *, engine_pool, emit):
        assert engine_pool is pool
        if args[-1] == "bad":
            raise ValueError("resume protocol hash mismatch")
        emit("summary")
        return 0

    assert _run_command(["ok"], main, pool, messages.append) == 0
    assert messages == ["summary\n"]
    assert _run_command(["bad"], main, pool, messages.append) == 1
    assert "resume protocol hash mismatch" in messages[-1]


def test_exact_judge_cache_reuses_across_instances_and_budget_changes_miss(tmp_path):
    from secpo.crsecpo.judge_cache import CachedJudge

    all_calls = []

    class Backend:
        fingerprint = {"provider": "mock", "model": "fixture"}
        _client = SimpleNamespace(base_url="https://example.test")

        def __init__(self, budget):
            self.max_completion_tokens = budget

        def generate_many(self, inputs):
            all_calls.extend(inputs)
            return [{"text": request["answer"], "finish_reason": request.get("finish", "stop")}
                    for request in inputs]

    path = tmp_path / "judge.sqlite"
    keep = lambda answer: answer["finish_reason"] == "stop"
    first = CachedJudge(Backend(100), path, cacheable=keep)
    same = {"prompt": "test", "answer": "exact text"}
    changed = same | {"prompt": "other"}
    missed = same | {"finish": "length"}
    assert first.generate_many([same, same, changed]) == [
        {"text": "exact text", "finish_reason": "stop"}] * 3
    assert all_calls == [same, changed]
    second = CachedJudge(Backend(100), path, cacheable=keep)
    assert second(same) == first(same)
    assert all_calls == [same, changed]
    assert second(missed)["finish_reason"] == first(missed)["finish_reason"] == "length"
    CachedJudge(Backend(200), path, cacheable=keep)(same)
    assert all_calls == [same, changed, missed, missed, same]


def test_exact_judge_cache_batches_reads_and_replays_compressed_and_old_text_rows(tmp_path):
    from secpo.crsecpo.judge_cache import CachedJudge
    from secpo.crsecpo.prompts import digest

    requests = [{"item": index} for index in range(550)]
    grade = {"text": "Verdict with a detailed rationale. " * 24, "metadata": ["á", "🦦"]}

    class Backend:
        fingerprint = {"model": "fixture"}
        max_completion_tokens = 256
        _client = SimpleNamespace(base_url="fixture")

        def generate_many(self, inputs):
            assert inputs == requests[1:]
            return [grade for _ in inputs]

    cache = CachedJudge(Backend(), tmp_path / "grades.sqlite", cacheable=lambda response: True)
    legacy = {"text": "Earlier grade"}
    key = digest("crsecpo-shared-judge-v1", cache.namespace, requests[0])
    with cache.database:
        cache.database.execute("INSERT INTO grades VALUES (?, ?)", (key, json.dumps(legacy)))
    inputs = requests + [requests[0], requests[-1]]
    expected = [legacy] + [grade] * (len(requests) - 1) + [legacy, grade]
    assert cache.generate_many(inputs) == expected
    assert cache.database.execute("SELECT count(*) FROM grades WHERE typeof(response)='blob'").fetchone() == (549,)

    queries = []
    cache.database.set_trace_callback(queries.append)
    assert cache.generate_many(inputs) == expected
    assert len([sql for sql in queries if sql.startswith("SELECT ")]) == 3
    cache.database.close()


@pytest.mark.parametrize("engine", ["vllm", "hf"])
def test_pair_worker_is_reused_across_independent_split_journals(tmp_path, monkeypatch, engine):
    from contextlib import contextmanager
    from secpo.crsecpo import pairs
    from secpo.crsecpo.json_io import load_jsonl
    from test_crsecpo_pairs import SPEC, ScriptedBackend, Tokenizer, candidate

    class Backend(ScriptedBackend):
        model_type = "llama"

        def generate_many(self, requests):
            return [self(request) for request in requests]

    opened = []
    tokenizer_loads = []
    backend = Backend()

    @contextmanager
    def worker(*_args, **_opts):
        opened.append(True)
        yield backend

    monkeypatch.setattr(pairs, "VLLMWorker", worker)
    def load_tokenizer(spec):
        tokenizer_loads.append(spec)
        return Tokenizer()

    monkeypatch.setattr(pairs.VLLMBackend, "load_tokenizer", load_tokenizer)
    monkeypatch.setattr(pairs.VLLMBackend, "identity_for", lambda *a, **k: {"fixture": True})
    if engine == "hf":
        def open_hf(spec, *, device):
            opened.append(True)
            backend.model = SimpleNamespace(config=SimpleNamespace(model_type="llama"))
            backend.tokenizer = load_tokenizer(spec)
            return backend

        (tmp_path / "config.json").write_text('{"model_type":"llama"}')
        monkeypatch.setattr(pairs, "HFBackend", open_hf)
        monkeypatch.setattr(pairs.VLLMBackend, "_local_snapshot", lambda *args: str(tmp_path))
    args, paths = [], []
    for split in ("train", "validation"):
        fixture = tmp_path / f"{split}.jsonl"
        fixture.write_text(json.dumps(candidate(id=split, split=split)) + "\n")
        journal = tmp_path / f"{split}_ordinary.jsonl"
        if args:
            args.append("--next-split")
        args += [str(fixture), "--ordinary-only", "--journal", str(journal),
                 "--max-candidates", "all", "--backend", engine,
                 "--model-id", SPEC.model_id, "--model-revision", SPEC.model_revision,
                 "--tokenizer-id", SPEC.tokenizer_id, "--tokenizer-revision", SPEC.tokenizer_revision]
        paths.append(journal)
    pairs.run_splits(args)
    assert opened == [True]
    assert tokenizer_loads == [SPEC]
    assert len(backend.requests) == 2 and all(r["kind"] == "ordinary" for r in backend.requests)
    assert all(len(load_jsonl(path)) == 1 for path in paths)
    pairs.run_splits(args)
    assert opened == [True] and len(backend.requests) == 2
    assert tokenizer_loads == [SPEC, SPEC]
    table = pairs.candidate_table_path(paths[-1])
    table.write_bytes(table.read_bytes() + b'{"id":"unexpected trailing row"}\n')
    with pytest.raises(ValueError, match="shared candidate table differs"):
        pairs.run_splits(args)
    assert opened == [True] and len(backend.requests) == 2


def test_hf_pair_pool_releases_weights_before_switching_model_or_device(monkeypatch):
    from contextlib import ExitStack
    from dataclasses import replace
    import weakref
    from secpo.crsecpo import pairs
    from test_crsecpo_pairs import SPEC

    previous = []

    class Backend:
        def __init__(self, spec, *, device):
            assert not previous or previous[-1]() is None
            previous.append(weakref.ref(self))

    monkeypatch.setattr(pairs, "HFBackend", Backend)
    with ExitStack() as stack:
        pool = pairs._PairWorkerPool(stack)
        assert pool.get_hf(SPEC, "cpu") is pool.get_hf(SPEC, "cpu")
        pool.get_hf(replace(SPEC, model_revision="b" * 40), "cpu")
        pool.get_hf(replace(SPEC, model_revision="b" * 40), "cuda")
    assert len(previous) == 3


def test_stage_one_passes_the_ordinary_journal_filenames(tmp_path, monkeypatch):
    import subprocess
    from pathlib import Path
    import os

    script_dir = tmp_path / "experiment"
    script_dir.mkdir()
    from shutil import copyfile
    source = Path(__file__).resolve().parents[1] / "scripts" / "experiment" / "01_generate_pairs.sh"
    copyfile(source, script_dir / source.name)
    (script_dir / "config.sh").write_text("""
PAIRS_DIR="$TEST_DIR/pairs"
TRAIN_CANDIDATES="$TEST_DIR/train.jsonl"
VAL_CANDIDATES="$TEST_DIR/validation.jsonl"
USE_JUDGE=0 PAIRS_BACKEND=vllm MAX_CANDIDATES=all MODEL_ID=base MODEL_REVISION=revision
TOKENIZER_ID=base TOKENIZER_REVISION=revision SEED=42 PAIR_PROMPT_VERSION=v2 DEVICE=cuda
PAIRS_GPU_MEM=0.9 PAIRS_MAX_LEN=2048 BATCH_SIZE=8
backup_work() { :; }
python() { printf '%s\n' "$@" > "$TEST_DIR/call"; }
""")
    subprocess.run(["bash", script_dir / source.name, "--ordinary-only"],
                   env=os.environ | {"TEST_DIR": str(tmp_path)}, check=True, capture_output=True)
    args = (tmp_path / "call").read_text().splitlines()
    assert args.count("--next-split") == 1 and args.count("--ordinary-only") == 2
    assert [args[index + 1] for index, arg in enumerate(args) if arg == "--journal"] == [
        str(tmp_path / "pairs" / "train_ordinary.jsonl"), str(tmp_path / "pairs" / "validation_ordinary.jsonl")]


def test_batched_policy_preserves_scores_and_gradients_and_enforces_token_guard():
    from secpo.trainer import SecPOTrainer

    class Policy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Embedding(10, 10)
            self.calls = []

        def forward(self, input_ids, attention_mask, use_cache):
            self.calls.append(tuple(input_ids.shape))
            return SimpleNamespace(logits=self.emb(input_ids) * attention_mask.unsqueeze(-1))

    model = Policy()
    trainer = object.__new__(SecPOTrainer)
    trainer.policy_pair_batching = True
    trainer.benchmark_policy_pairs = False
    trainer.policy_pair_max_tokens = 64
    inputs = {}
    for kind, length in (("policy_chosen", 5), ("policy_rejected", 6)):
        ids = torch.arange(length).unsqueeze(0)
        inputs[f"{kind}_input_ids"] = inputs[f"{kind}_labels"] = ids
        inputs[f"{kind}_attention_mask"] = torch.ones_like(ids)
    separate = trainer._separate_policy_scores(model, inputs)
    separate_grad = torch.autograd.grad(sum(score.sum() for score in separate), model.parameters())[0]
    assert model.calls == [(1, 5), (1, 6)]
    model.calls.clear()
    fused = trainer._policy_scores(model, inputs)
    fused_grad = torch.autograd.grad(sum(score.sum() for score in fused), model.parameters())[0]
    assert model.calls == [(2, 6)]
    for expected, actual in zip(separate, fused):
        torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(fused_grad, separate_grad)
    model.calls.clear()
    trainer.policy_pair_max_tokens = 10
    trainer._policy_scores(model, inputs)
    assert model.calls == [(1, 5), (1, 6)]


def test_selected_llama_projection_matches_scores_and_gradients():
    from transformers import LlamaConfig, LlamaForCausalLM
    from inspect import signature
    from secpo.trainer import model_sequence_logps

    torch.manual_seed(42)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
                                       num_hidden_layers=1, num_attention_heads=2)).eval()
    assert "logits_to_keep" in signature(model.forward).parameters
    ids = torch.tensor([[1, 4, 9, 5, 6, 7, 8], [1, 4, 6, 3, 2, 0, 0]])
    labels = torch.tensor([[-100, -100, -100, -100, 6, 7, 8], [-100, -100, -100, 3, 2, -100, -100]])
    args = {"input_ids": ids, "attention_mask": ids.ne(0).long(), "labels": labels}
    sizes = []
    handle = model.lm_head.register_forward_hook(lambda _model, batch, _out: sizes.append(batch[0].shape[1]))
    params = (model.lm_head.weight, model.model.embed_tokens.weight)
    try:
        full = model_sequence_logps(model, **args)
        full_grads = torch.autograd.grad(full.sum(), params)
        compact = model_sequence_logps(model, **args, selective_logits=True)
        compact_grads = torch.autograd.grad(compact.sum(), params)
    finally:
        handle.remove()
    assert sizes == [7, 4]
    torch.testing.assert_close(full, compact)
    for expected, actual in zip(full_grads, compact_grads):
        torch.testing.assert_close(expected, actual)


def test_validation_batches_matching_greedy_rows_and_strips_batch_eos_padding(monkeypatch):
    from secpo.crsecpo import validation
    from secpo.crsecpo.inference import GenerationConfig, ModelSpec, make_request

    class Tokenizer:
        pad_token_id, eos_token_id = 0, 2

        def apply_chat_template(self, messages, **_opts):
            return messages[-1]["content"]

        def __call__(self, rendered, **_opts):
            ids = torch.tensor([[int(word) for word in rendered.split()]])
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

        def decode(self, tokens, **_opts):
            return " ".join(str(t) for t in tokens)

    class Policy:
        device = torch.device("cpu")
        config = SimpleNamespace(max_position_embeddings=32)
        generation_config = SimpleNamespace(eos_token_id=2)

        def __init__(self):
            self.calls = []

        def generate(self, input_ids, **options):
            self.calls.append((tuple(input_ids.shape), options["do_sample"]))
            rows = [[9, 2] if ids[0] == 1 else [8, 9, 2] for ids in input_ids.tolist()]
            width = max(map(len, rows))
            return torch.cat([input_ids, torch.tensor([row + [0] * (width - len(row)) for row in rows])], dim=1)

    monkeypatch.setattr(validation, "get_peft_model_state_dict", lambda _: {"x": torch.ones(1)})
    spec = ModelSpec("llama", "a" * 40, "llama", "a" * 40)
    model = Policy()
    policy = validation.ValidationPolicy(model, Tokenizer(), spec, generation_batch_size=4)
    rows = [make_request([{"role": "user", "content": text}], tokenizer=policy.tokenizer,
                         model_spec=spec, config=GenerationConfig(3, temperature, .95),
                         seed=42, kind="evaluation_framed", backend_identity=policy.fingerprint)
            for text, temperature in [("1 3", 0), ("4 3", 0), ("5 4 3", 0), ("6 3", .7)]]
    expected = [policy(row) for row in rows]
    model.calls.clear()
    actual = policy.generate_many(rows)
    assert actual == expected
    assert model.calls == [((1, 2), True), ((2, 2), False), ((1, 3), False)]

    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(1)
    actual_model = LlamaForCausalLM(LlamaConfig(vocab_size=16, hidden_size=16, intermediate_size=32,
                                              num_hidden_layers=1, num_attention_heads=2,
                                              max_position_embeddings=32, eos_token_id=2, pad_token_id=0)).eval()
    actual_policy = validation.ValidationPolicy(actual_model, Tokenizer(), spec, generation_batch_size=4)
    serial = [actual_policy(request)["generated_token_ids"] for request in rows[:2]]
    batched = [answer["generated_token_ids"] for answer in actual_policy.generate_many(rows[:2])]
    assert serial == batched



def test_generation_journal_flushes_once_and_reopens_a_torn_batch(tmp_path, monkeypatch):
    import os
    from secpo.crsecpo.inference import JournalBackend
    from secpo.crsecpo.prompts import digest

    path = tmp_path / "journal.jsonl"
    answer = {"text": "fixture", "finish_reason": "stop"}
    journal = JournalBackend(lambda req: answer, path)
    journal({"id": 0})  # Claim the journal before counting data flushes.
    actual_fsync = os.fsync
    calls = []

    def fsync(fd):
        calls.append(fd)
        return actual_fsync(fd)

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", fsync)
        journal.record_batch([{"id": i} for i in (1, 2, 3)], lambda reqs: [answer] * len(reqs))
    assert len(calls) == 1
    data = path.read_bytes().splitlines(keepends=True)
    path.write_bytes(b"".join(data[:-1] + [data[-1][:-5]]))
    restored = JournalBackend(lambda req: answer, path)
    assert set(restored.entries) == {digest({"id": i}) for i in (0, 1, 2)}
    assert restored({"id": 3}) == answer


def test_selective_sft_matches_token_normalized_gradient_accumulation(tmp_path):
    from transformers import LlamaConfig, LlamaForCausalLM, Trainer, TrainingArguments
    from secpo.trainer import SelectiveSFTTrainer

    torch.manual_seed(1)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=16, hidden_size=16, intermediate_size=24,
                                       num_hidden_layers=1, num_attention_heads=2)).eval()
    args = TrainingArguments(output_dir=str(tmp_path), gradient_accumulation_steps=2, report_to=[])
    full = Trainer(model=model, args=args)
    sliced = SelectiveSFTTrainer(model=model, args=args)
    assert full.model_accepts_loss_kwargs == sliced.model_accepts_loss_kwargs
    batch = []
    for labels in ([-100, -100, -100, 4, 5], [-100, 1, 2, 3, 4, 5, 6]):
        input_ids = torch.arange(len(labels)).unsqueeze(0)
        batch.append({"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids),
                      "labels": torch.tensor([labels])})
    total = sum((item["labels"][:, 1:] != -100).sum() for item in batch)
    scores = []
    sizes = []
    handle = model.lm_head.register_forward_hook(lambda _model, inputs, _: sizes.append(inputs[0].shape[1]))
    parameters = (model.lm_head.weight, model.model.embed_tokens.weight)
    try:
        for trainer in (full, sliced):
            losses = [trainer.compute_loss(model, item, num_items_in_batch=total) for item in batch]
            grads = torch.autograd.grad(sum(losses), parameters)
            scores.append((torch.stack(losses), grads))
    finally:
        handle.remove()
    assert sizes == [5, 7, 2, 6]
    torch.testing.assert_close(scores[0][0], scores[1][0])
    for expected, actual in zip(scores[0][1], scores[1][1]):
        torch.testing.assert_close(expected, actual)


def test_validation_cache_reuses_across_checkpoints_and_failed_probe_goes_serial(monkeypatch):
    from secpo.crsecpo import validation
    from secpo.crsecpo.evaluation import _request
    from secpo.crsecpo.inference import GenerationConfig, ModelSpec

    class Tokenizer:
        pad_token_id, eos_token_id = 0, 2
        renders = 0
        encodes = 0

        def apply_chat_template(self, messages, **_opts):
            self.renders += 1
            return messages[-1]["content"]

        def __call__(self, rendered, **_opts):
            self.encodes += 1
            ids = torch.tensor([[int(word) for word in rendered.split()]])
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

        def decode(self, tokens, **_opts):
            return " ".join(map(str, tokens))

    class Model:
        device = torch.device("cpu")
        config = SimpleNamespace(max_position_embeddings=32)
        generation_config = SimpleNamespace(eos_token_id=2)

        def __init__(self, diverge):
            self.diverge, self.calls = diverge, []

        def generate(self, input_ids, **_options):
            size = input_ids.shape[0]
            self.calls.append(size)
            code = 8 if size > 1 and self.diverge else 9
            return torch.cat((input_ids, torch.tensor([[code, 2]] * size)), dim=1)

    monkeypatch.setattr(validation, "get_peft_model_state_dict", lambda model: {"adapter": torch.tensor([model.diverge])})
    spec = ModelSpec("llama", "a" * 40, "llama", "a" * 40)
    tokenizer = Tokenizer()
    cache = validation.ValidationPromptCache(tokenizer)
    for diverge in (False, True):
        model = Model(diverge)
        policy = validation.ValidationPolicy(model, tokenizer, spec, generation_batch_size=4,
                                             prompt_cache=cache, verify_batching=True)
        requests = [_request(policy, [{"role": "user", "content": text}], GenerationConfig(2, 0), 42, "test")
                    for text in ("1 3", "1 4")]
        assert all(answer["generated_token_ids"] == [9, 2] for answer in policy.generate_many(requests))
        assert policy._batch_verified is not diverge
        assert model.calls == [2, 1, 1]
        assert all(answer["generated_token_ids"] == [9, 2] for answer in policy.generate_many(requests))
        assert model.calls == ([2, 1, 1, 1, 1] if diverge else [2, 1, 1, 2])
    assert tokenizer.renders == tokenizer.encodes == 2


def test_colab_optimization_defaults_enable_only_fresh_runs(tmp_path):
    import os
    from pathlib import Path
    import subprocess

    repo = Path(__file__).resolve().parents[1]
    env = {key: value for key, value in os.environ.items() if key not in {
        "SELECTIVE_POLICY_LOGITS", "VALIDATION_GENERATION_BATCH_SIZE", "POLICY_PAIR_BATCHING",
    }}
    env.update(REPO_ROOT=str(repo), CFG_DIR=str(tmp_path), MODEL_ID="model", MODEL_REVISION="a" * 40,
               TRAIN_OUT="train", FROZEN_DIR="frozen", PAIRS_DIR="pairs", VAL_CANDIDATES="held-out",
               SAVE_STEPS="6", SEED="42", OPENAI_JUDGE_MODEL="", VALIDATION_JUDGE_STEPS="6",
               VALIDATION_JUDGE_BATCH_SIZE="32", TRAIN_BATCH="1", GRAD_ACCUM="64")
    path = tmp_path / "train_experiment.json"
    command = [sys.executable, str(repo / "scripts" / "experiment" / "_make_train_config.py")]
    subprocess.run(command, env=env, check=True, capture_output=True)
    fresh = json.loads(path.read_text())
    assert fresh["save_steps"] == 6 and fresh["validation_judge_steps"] == 6 and fresh["eval_steps"] == 1
    assert fresh["selective_policy_logits"] and fresh["validation_verify_batching"]
    assert fresh["validation_length_bucketing"] and fresh["validation_adaptive_batching"]
    assert fresh["eval_policy_pair_batching"] and fresh["preference_eval_batch_size"] == 2
    assert fresh["validation_generation_batch_size"] == 4
    assert not fresh["policy_pair_batching"]
    path.write_text(json.dumps({"save_steps": 8, "save_total_limit": 2, "validation_judge_steps": 1}))
    subprocess.run(command, env=env, check=True, capture_output=True)
    legacy = json.loads(path.read_text())
    assert legacy["save_steps"] == 8
    assert not legacy["selective_policy_logits"] and not legacy["validation_verify_batching"]
    assert legacy["validation_generation_batch_size"] == 1
    assert not legacy["validation_length_bucketing"] and legacy["validation_judge_steps"] == 1
    assert not legacy["validation_adaptive_batching"] and not legacy["eval_policy_pair_batching"]
    assert legacy["preference_eval_batch_size"] is None


def test_validation_length_buckets_keep_serial_tokens_and_split_oom(monkeypatch):
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    from secpo.crsecpo import validation
    from secpo.crsecpo.evaluation import _request
    from secpo.crsecpo.inference import GenerationConfig, ModelSpec

    class Tokenizer:
        pad_token_id, eos_token_id = 0, 2

        def apply_chat_template(self, messages, **_opts):
            return messages[-1]["content"]

        def __call__(self, rendered, **_opts):
            ids = torch.tensor([[int(token) for token in rendered.split()]])
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

        def decode(self, tokens, **_opts):
            return " ".join(map(str, tokens))

    monkeypatch.setattr(validation, "get_peft_model_state_dict", lambda _: {"adapter": torch.ones(1)})
    torch.manual_seed(111)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=17, hidden_size=16, intermediate_size=32,
                                         num_hidden_layers=1, num_attention_heads=2,
                                         max_position_embeddings=64, eos_token_id=2, pad_token_id=0)).eval()
    spec = ModelSpec("llama", "a" * 40, "llama", "a" * 40)
    policy = validation.ValidationPolicy(model, Tokenizer(), spec, generation_batch_size=4,
                                         verify_batching=True, length_bucketing=True)
    requests = [_request(policy, [{"role": "user", "content": text}], GenerationConfig(4, 0), 42, "test")
                for text in ("7 5 6 3", "1 5", "9 4 3 8 6", "1 3 5", "6 5 3 4 5 9")]
    serial = [policy(request) for request in requests]
    shapes = []
    normal_generate = model.generate

    def generate(input_ids, attention_mask, **kwargs):
        shapes.append((input_ids.shape[0], attention_mask.sum(dim=-1).tolist()))
        if input_ids.shape[0] > 2:
            raise torch.OutOfMemoryError("injected")
        assert torch.all(input_ids[attention_mask == 0] == 0)
        return normal_generate(input_ids=input_ids, attention_mask=attention_mask, **kwargs)

    monkeypatch.setattr(model, "generate", generate)
    assert policy.generate_many(requests) == serial
    assert policy._mixed_verified is True
    assert shapes == [(4, [2, 3, 4, 5]), (2, [2, 3]), (1, [2]), (1, [3]),
                      (2, [4, 5]), (1, [6])]


def test_grade_queue_resumes_pending_validation_and_grades_test_without_policy(tmp_path, monkeypatch):
    from threading import Event, Thread
    from secpo.crsecpo import grade_queue
    from secpo.crsecpo.evaluation import run_evaluation
    from secpo.crsecpo.inference import GenerationConfig
    from test_crsecpo_evaluation import Backend, candidate

    started, release = Event(), Event()

    class PausedJudge(Backend):
        def __call__(self, request):
            started.set()
            if not release.wait(5):
                raise RuntimeError("test didn't release the API judge")
            return super().__call__(request)

    judge = PausedJudge("judge", judge=True)
    monkeypatch.setattr(grade_queue, "_backend_from_config", lambda *args, **kwargs: judge)
    opts = dict(rubric="fixture", generation_config=GenerationConfig())
    config = {"judge_model": {"provider": "openai"}}
    queue = tmp_path / "queue"
    arm = tmp_path / "sft"
    snapshot = arm / "validation/step-000001/adapter"
    policy = Backend()
    run_evaluation([candidate(split="validation")], {"validation": policy}, judge,
                   snapshot, **opts, validation=True, defer_grading=True)
    grade_queue.submit_validation_arm(queue, arm, config)
    failures = []

    def worker():
        try:
            grade_queue.drain(queue, poll_interval=0.01)
        except Exception as error:
            failures.append(error)

    thread = Thread(target=worker)
    thread.start()
    try:
        assert started.wait(5)
        assert not (snapshot.parent / "metrics.json").exists()
        # A second policy can finish generation while the first API request stalls.
        other = tmp_path / "eval/dpo"
        run_evaluation([candidate()], {"dpo": policy}, judge, other, **opts, defer_grading=True)
        assert not (other / "summary.json").exists()
        grade_queue.submit(queue, other, config)
        assert len(policy.calls) == 3
    finally:
        (queue / "finish").touch()
        release.set()
        thread.join(10)
    assert not thread.is_alive() and not failures
    assert (snapshot.parent / "metrics.json").is_file()
    assert (other / "summary.json").is_file() and not (other / "test_answers.json").exists()
    assert len(judge.calls) == 3
    grade_queue.submit_validation_arm(queue, arm, config)
    assert not list(queue.glob("*.job"))


def test_microbatch_losses_flush_once_per_optimizer_update(tmp_path, monkeypatch):
    import torch
    from secpo.crsecpo import validation

    recorder = validation.ProgressRecorder(SimpleNamespace(output_dir=tmp_path, validation_judge_config={}), [])
    writes = []
    original_write = validation.atomic_write_json

    def write(path, value):
        writes.append(path)
        original_write(path, value)

    monkeypatch.setattr(validation, "atomic_write_json", write)
    loss = torch.tensor(0.125, requires_grad=True)
    recorder.record_batch(1, loss)
    with torch.no_grad():
        loss.add_(1)
    recorder.record_batch(1, loss)
    recorder.record_batch(1, torch.tensor(float("nan")))
    assert not writes and all(not item.requires_grad for item in recorder.batches)
    recorder.on_step_end(None, SimpleNamespace(global_step=1), None)
    recorder.on_step_end(None, SimpleNamespace(global_step=1), None)
    assert len(writes) == 1
    assert json.loads(writes[0].read_text()) == {
        "step": 1, "training_batch_losses": [0.125, 1.125, None]}
    recorder.record_batch(2, torch.tensor(0.25))
    # A restart still needs to replay the in-flight update, so no step-2 log exists.
    recorder.on_train_begin(None, SimpleNamespace(global_step=1), None)
    assert not recorder.batches and len(writes) == 1


def test_openai_judge_refills_before_slow_request_and_flushes_for_resume(tmp_path):
    from threading import Event, Thread
    from secpo.crsecpo.evaluation import _journaled_responses
    from secpo.crsecpo.inference import JournalBackend
    from secpo.crsecpo.openai_judge import OpenAIJudgeBackend

    release = Event()
    durable = Event()
    calls, failures, ordered = [], [], []

    class Backend(OpenAIJudgeBackend):
        concurrency = 2

        def __init__(self):
            pass

        def __call__(self, request):
            index = request["index"]
            calls.append(index)
            if index == 0 and not release.wait(5):
                raise RuntimeError("fixture did not release slow request")
            return {"text": str(index), "finish_reason": "stop"}

    class Journal(JournalBackend):
        def _append_many(self, rows):
            super()._append_many(rows)
            if all(self.completed({"index": index}) for index in (1, 2)):
                durable.set()

    requests = [{"index": idx} for idx in range(3)]
    path = tmp_path / "judge.jsonl"

    def run():
        try:
            ordered.extend(_journaled_responses(Journal(Backend(), path), requests, batch_size=2, stream=True))
        except Exception as error:
            failures.append(error)

    thread = Thread(target=run)
    thread.start()
    try:
        assert durable.wait(4), "second journal chunk did not progress while the first request stalled"
        assert len(calls) == 3
        assert {json.loads(line)["request"]["index"] for line in path.read_text().splitlines()} == {1, 2}
    finally:
        release.set()
        thread.join(8)
    assert not thread.is_alive() and not failures
    assert [r["text"] for r in ordered] == ["0", "1", "2"]
    assert _journaled_responses(Journal(Backend(), path), requests, batch_size=2, stream=True) == ordered
    assert len(calls) == 3


def test_shared_judge_cooldown_honors_retry_after(monkeypatch):
    import sys
    from types import ModuleType
    from secpo.crsecpo import openai_judge

    fake = ModuleType("openai")

    class RateLimitError(Exception):
        response = SimpleNamespace(headers={"retry-after-ms": "2500"})

    fake.RateLimitError = RateLimitError
    fake.APITimeoutError = type("APITimeoutError", (Exception,), {})
    fake.APIConnectionError = type("APIConnectionError", (Exception,), {})
    fake.InternalServerError = type("InternalServerError", (Exception,), {})
    calls = []
    tick = [10.0]

    def create(**kwargs):
        calls.append((tick[0], kwargs["messages"]))
        if len(calls) == 1:
            raise RateLimitError()
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"), finish_reason="stop")])

    def openai(*, max_retries):
        assert max_retries == 0
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    fake.OpenAI = openai
    monkeypatch.setitem(sys.modules, "openai", fake)
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    monkeypatch.setattr(openai_judge, "time", SimpleNamespace(
        monotonic=lambda: tick[0], sleep=lambda seconds: tick.__setitem__(0, tick[0] + seconds)))
    judge = openai_judge.OpenAIJudgeBackend("fixture", max_retries=1)
    with pytest.raises(RuntimeError, match="failed after"):
        judge({"messages": ["first"]})
    # Even after the first request exhausts its retries, the next worker waits.
    assert judge({"messages": ["next"]})["text"] == "ok"
    assert calls == [(10.0, ["first"]), (12.5, ["next"])]


def test_streamed_exact_cache_replays_only_successes_with_in_order_results(tmp_path):
    from secpo.crsecpo.judge_cache import CachedJudge

    calls = []

    class Backend:
        fingerprint = {"provider": "fixture"}
        max_completion_tokens = 100
        _client = SimpleNamespace(base_url="https://example.test")

        def iter_completed(self, requests):
            requests = list(requests)
            calls.append([request["value"] for request in requests])
            for index, request in reversed(list(enumerate(requests))):
                value = request["value"]
                yield index, (ValueError("mock failure") if value == "bad" else {"text": value})

    first = CachedJudge(Backend(), tmp_path / "grades.sqlite", cacheable=lambda _: True)
    requests = [{"value": value} for value in ("good", "bad", "also good", "good")]
    assert list(first.iter_completed(requests))[:1] == [(2, {"text": "also good"})]
    replay = CachedJudge(Backend(), tmp_path / "grades.sqlite", cacheable=lambda _: True)
    results = replay.generate_many(requests)
    assert results[0] == results[3] == {"text": "good"} and results[2] == {"text": "also good"}
    assert isinstance(results[1], ValueError)
    assert calls == [["good", "bad", "also good"], ["bad"]]


def test_adaptive_validation_capacity_uses_headroom_and_stops_after_oom(monkeypatch):
    from secpo.crsecpo.validation import ValidationBatchCapacity

    gib = 1024 ** 3
    available = [gib]
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (available[0], 80 * gib))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _: 0)
    plan = ValidationBatchCapacity(8, torch.device("cuda"), adaptive=True)
    for _ in range(2):
        plan.succeeded(8)
    assert plan.size == 8
    available[0] = 20 * gib
    for size in (8, 8, 16, 16, 32, 32):
        plan.succeeded(size)
    assert plan.size == 32
    plan.oom(32)
    for _ in range(4):
        plan.succeeded(16)
    assert plan.size == 16
    plan.oom(16)
    assert plan.size == 8


def test_validation_hint_lookup_checks_only_the_previous_step_and_handles_gaps(tmp_path, monkeypatch):
    from pathlib import Path
    from secpo.crsecpo.validation import _previous_validation_lengths

    def write(step, name, text):
        path = tmp_path / f"step-{step:06}" / name / "length_hints.json"
        path.parent.mkdir(parents=True)
        path.write_text(text)
        return path

    old = write(1, "adapter", '{"old": 4}')
    write(5, "a", '{"a": 7}')
    latest = write(5, "b", '{"b": 11, "zero": 0, "bool": true}')
    write(9, "future", '{"later": 6}')
    (tmp_path / "step-scratch").mkdir()
    visited = []
    glob = Path.glob
    def track(path, pattern):
        visited.append(path)
        return glob(path, pattern)
    monkeypatch.setattr(Path, "glob", track)
    assert _previous_validation_lengths(tmp_path, 6) == {"b": 11}
    assert visited == [latest.parent.parent]
    assert _previous_validation_lengths(tmp_path, 8) == {"b": 11}
    assert old.parent.parent not in visited
    latest.write_text("{")
    assert _previous_validation_lengths(tmp_path, 7) == {}
    assert _previous_validation_lengths(tmp_path, 4) == {"old": 4}
    assert _previous_validation_lengths(tmp_path, 1) == {}


def test_validation_uses_previous_decode_lengths_but_keeps_output_order(monkeypatch, tmp_path):
    from secpo.crsecpo import validation
    from secpo.crsecpo.evaluation import _request
    from secpo.crsecpo.inference import GenerationConfig, ModelSpec

    class Tokenizer:
        pad_token_id, eos_token_id = 0, 2

        def apply_chat_template(self, messages, **_opts):
            return messages[-1]["content"]

        def __call__(self, rendered, **_opts):
            ids = torch.tensor([[int(v) for v in rendered.split()]])
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

        def decode(self, tokens, **_opts):
            return " ".join(map(str, tokens))

    class Model:
        device = torch.device("cpu")
        config = SimpleNamespace(max_position_embeddings=100)
        generation_config = SimpleNamespace(eos_token_id=2)

        def __init__(self):
            self.calls = []

        def generate(self, input_ids, attention_mask, **_kwargs):
            rows = [ids[mask.bool()][0].item() for ids, mask in zip(input_ids, attention_mask)]
            self.calls.append(rows)
            return torch.cat((input_ids, torch.tensor([[token + 10, 2] for token in rows])), dim=1)

    monkeypatch.setattr(validation, "get_peft_model_state_dict", lambda _: {"adapter": torch.ones(1)})
    model = Model()
    policy = validation.ValidationPolicy(model, Tokenizer(), ModelSpec("llama", "a" * 40, "llama", "a" * 40),
                                         generation_batch_size=2, length_bucketing=True,
                                         adaptive_batching=True, verify_batching=True,
                                         previous_lengths={"0": 10, "1": 50, "2": 12, "3": 55})
    requests = [_request(policy, [{"role": "user", "content": text}], GenerationConfig(3, 0), 42, "test")
                | {"sample_id": str(index)}
                for index, text in enumerate(("3 4", "4 5 6", "5 6 7 8", "6 7 8 9 10"))]
    outputs = policy.generate_many(requests)
    assert model.calls == [[3, 5], [3], [5], [4, 6]]
    assert [answer["generated_token_ids"] for answer in outputs] == [[token, 2] for token in (13, 14, 15, 16)]
    assert policy.observed_lengths == {"0": 2, "1": 2, "2": 2, "3": 2}

    from secpo.crsecpo.inference import JournalBackend

    policy._batch_verified = policy._mixed_verified = None
    policy._verified_size = 0
    original_generate = model.generate

    def interrupt_second_batch(input_ids, attention_mask, **kwargs):
        if input_ids.shape[0] == 2 and attention_mask[0].sum() == 3:
            raise KeyboardInterrupt()
        return original_generate(input_ids, attention_mask, **kwargs)

    model.calls.clear()
    path = tmp_path / "generation_fixture.jsonl"
    journal = JournalBackend(policy, path)
    with monkeypatch.context() as interruption:
        interruption.setattr(model, "generate", interrupt_second_batch)
        with pytest.raises(KeyboardInterrupt):
            journal.fill_answers(requests, backend=policy, usable=lambda r: r["finish_reason"] == "stop")
    assert model.calls == [[3, 5], [3], [5]]
    journal = JournalBackend(policy, path)
    assert [journal.completed(req) for req in requests] == [outputs[0], None, outputs[2], None]
    model.calls.clear()
    policy.observed_lengths.clear()
    journal.fill_answers(requests, backend=policy, usable=lambda r: r["finish_reason"] == "stop")
    assert model.calls == [[4, 6]]
    assert [journal.completed(req) for req in requests] == outputs
    from secpo.crsecpo.evaluation import _compact_completions
    _compact_completions(journal, requests, None, defer_grading=True)
    assert policy.observed_lengths == {"0": 2, "1": 2, "2": 2, "3": 2}


def test_preference_fast_eval_preserves_metrics_with_partial_batch_and_falls_back(tmp_path):
    from contextlib import contextmanager
    from datasets import Dataset
    from transformers import TrainingArguments
    from secpo.trainer import SecPOTrainer, secpo_preference_metrics

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.adapter = torch.nn.Parameter(torch.tensor(2.0))
            self.disabled = False
            self.calls = []
            self.fault = None

        @contextmanager
        def disable_adapter(self):
            self.disabled = True
            try:
                yield
            finally:
                self.disabled = False

        def forward(self, input_ids, attention_mask, use_cache=False):
            self.calls.append((len(input_ids), self.disabled, self.training))
            if self.fault == "oom" and len(input_ids) > 2:
                raise torch.OutOfMemoryError("fixture")
            logits = torch.zeros((*input_ids.shape, 8), device=input_ids.device)
            if not self.disabled:
                logits[..., 3] = self.adapter * (1 if len(input_ids) <= 2 or self.fault != "drift" else -2)
            return SimpleNamespace(logits=logits)

    def collate(examples):
        result = {}
        for prefix in ("policy", "reference"):
            for choice, token in (("chosen", 3), ("rejected", 4)):
                inputs = [torch.tensor([1] + [token] * item["width"]) for item in examples]
                ids = torch.nn.utils.rnn.pad_sequence(inputs, batch_first=True)
                mask = ids.ne(0).long()
                labels = ids.masked_fill(mask == 0, -100)
                labels[:, 0] = -100
                for name, value in (("input_ids", ids), ("attention_mask", mask), ("labels", labels)):
                    result[f"{prefix}_{choice}_{name}"] = value
        return result

    dataset = Dataset.from_dict({"width": [1, 3, 2, 3, 1, 2, 1, 5, 2]})
    model = Model()

    def trainer(batch, fast):
        return SecPOTrainer(model=model, eval_dataset=dataset, data_collator=collate,
                            compute_metrics=secpo_preference_metrics, cache_reference_eval=True,
                            eval_baseline_batch_size=2 if fast else None,
                            eval_policy_pair_batching=fast,
                            args=TrainingArguments(output_dir=tmp_path, use_cpu=True, report_to="none",
                                                   remove_unused_columns=False, per_device_eval_batch_size=batch))

    ordinary = trainer(2, False).evaluate()
    optimized = trainer(4, True)
    model.calls.clear()
    result = optimized.evaluate()
    assert optimized._eval_fast_verified is True
    assert (8, False, False) in model.calls
    for key in ("eval_loss", "eval_preference_accuracy", "eval_reward_margin"):
        assert result[key] == pytest.approx(ordinary[key], abs=1e-6)
    for fault in ("oom", "drift"):
        model.fault = fault
        result = optimized.evaluate()
        assert optimized._eval_fast_verified is False
        for key in ("eval_loss", "eval_preference_accuracy", "eval_reward_margin"):
            assert result[key] == pytest.approx(ordinary[key], abs=1e-6)
    model.fault = None
    optimized._eval_fast_verified = None
    model.train()
    model.calls.clear()
    optimized.compute_loss(model, collate([{"width": 2}, {"width": 3}]))
    assert model.calls == [(2, False, True), (2, False, True), (2, True, True), (2, True, True)]


def test_in_process_async_judge_owns_its_sqlite_connection(tmp_path, monkeypatch):
    import sqlite3
    from secpo.crsecpo import validation

    monkeypatch.delenv("CRSECPO_VALIDATION_GRADE_QUEUE", raising=False)
    config = SimpleNamespace(output_dir=str(tmp_path), validation_judge_config={"judge_model": {"provider": "openai"}})
    monkeypatch.setattr(validation, "_backend_from_config", lambda *a, **kw: sqlite3.connect(":memory:"))
    monkeypatch.setattr(validation, "grade_deferred_validation",
                        lambda dest, db: db.execute("select 1").fetchone()[0])
    reports = []
    monkeypatch.setattr(validation, "write_validation_counts", lambda dest, report: reports.append(report))
    recorder = validation.ProgressRecorder(config, [])
    for step in range(2):
        recorder.submit_grading(tmp_path / f"step-{step}" / "adapter")
    recorder.close()
    assert reports == [1, 1]


@pytest.mark.parametrize("fail", [False, True])
def test_validation_releases_results_and_model_frames_without_cyclic_gc(monkeypatch, fail):
    import gc
    import weakref
    from secpo.crsecpo import validation

    calls, buffers = [], []
    class Model:
        device = torch.device("cpu")

        def generate(self, input_ids):
            calls.append(input_ids.flatten().tolist())
            if fail:
                raise torch.OutOfMemoryError("batch")
            return torch.cat((input_ids, torch.ones_like(input_ids)), dim=1)

    class Tokens(list):
        pass

    class Policy(validation.ValidationPolicy):
        def _prepare_request(self, request):
            return {"input_ids": torch.tensor([[request["index"]]])}, 1

        def _generation_options(self, request):
            return {}, {2}

        def _decode_response(self, request, length, tokens, stops):
            return {"generated_token_ids": Tokens(tokens)}

        def __call__(self, request):
            calls.append([request["index"]])
            def allocate():
                scratch = torch.ones(1024)
                buffers.append(weakref.ref(scratch))
                raise ValueError("allocation")
            try:
                allocate()
            except ValueError as error:
                raise torch.OutOfMemoryError("row") from error

    monkeypatch.setattr(validation, "get_peft_model_state_dict", lambda _: {"x": torch.ones(1)})
    enabled = gc.isenabled()
    gc.disable()
    try:
        policy = Policy(Model(), None, None, generation_batch_size=4)
        owner = weakref.ref(policy)
        answers = policy.generate_many([{"index": i, "seed": 1, "max_new_tokens": 1, "temperature": 0}
                                        for i in range(4)])
        del policy
        assert owner() is None
        if fail:
            assert calls == [[0, 1, 2, 3], [0, 1], [0], [1], [2, 3], [2], [3]]
            assert all(isinstance(item, torch.OutOfMemoryError) and str(item) == "row"
                       and isinstance(item.__cause__, ValueError) for item in answers)
            assert len(buffers) == 4 and all(ref() is None for ref in buffers)
        else:
            assert calls == [[0, 1, 2, 3]]
            assert [item["generated_token_ids"] for item in answers] == [[1]] * 4
            tokens = [weakref.ref(item["generated_token_ids"]) for item in answers]
            del answers
            assert all(ref() is None for ref in tokens)
    finally:
        if enabled:
            gc.enable()
