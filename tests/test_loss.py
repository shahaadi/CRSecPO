from __future__ import annotations

import torch
import torch.nn.functional as F

from secpo.loss import IGNORE_INDEX, secpo_loss, selected_sequence_logps, sequence_logps


def test_secpo_loss_matches_benign_reference_equation() -> None:
    policy_chosen = torch.tensor([-1.2, -2.0], dtype=torch.float64)
    policy_rejected = torch.tensor([-2.7, -1.5], dtype=torch.float64)
    reference_chosen = torch.tensor([-0.8, -2.4], dtype=torch.float64)
    reference_rejected = torch.tensor([-1.1, -2.1], dtype=torch.float64)
    beta = 0.1

    output = secpo_loss(
        policy_chosen,
        policy_rejected,
        reference_chosen,
        reference_rejected,
        beta=beta,
    )

    # Equation (5): the policy margin is evaluated on the attacked prompt,
    # while the reference margin is evaluated on the corresponding clean
    # prompt.
    expected_logits = (policy_chosen - policy_rejected) - (
        reference_chosen - reference_rejected
    )
    expected_losses = -F.logsigmoid(beta * expected_logits)

    torch.testing.assert_close(output.logits, expected_logits)
    torch.testing.assert_close(output.losses, expected_losses)
    torch.testing.assert_close(
        output.chosen_rewards, beta * (policy_chosen - reference_chosen)
    )
    torch.testing.assert_close(
        output.rejected_rewards, beta * (policy_rejected - reference_rejected)
    )


def test_secpo_loss_has_preference_improving_policy_gradients() -> None:
    policy_chosen = torch.tensor([-1.4, -0.9], dtype=torch.float64, requires_grad=True)
    policy_rejected = torch.tensor([-1.0, -1.7], dtype=torch.float64, requires_grad=True)
    reference_chosen = torch.tensor([-1.1, -1.3], dtype=torch.float64)
    reference_rejected = torch.tensor([-1.6, -1.2], dtype=torch.float64)
    beta = 0.2

    output = secpo_loss(
        policy_chosen,
        policy_rejected,
        reference_chosen,
        reference_rejected,
        beta=beta,
    )
    output.losses.mean().backward()

    # Gradient descent must raise log pi(chosen|x_adv) and lower
    # log pi(rejected|x_adv). Check the exact derivative as well as its sign.
    expected_factor = beta * torch.sigmoid(-beta * output.logits.detach()) / 2
    torch.testing.assert_close(policy_chosen.grad, -expected_factor)
    torch.testing.assert_close(policy_rejected.grad, expected_factor)
    assert torch.all(policy_chosen.grad < 0)
    assert torch.all(policy_rejected.grad > 0)


def test_sequence_logps_uses_only_labeled_response_tokens() -> None:
    logits = torch.tensor(
        [
            [
                [2.0, 0.0, -1.0],
                [-0.5, 1.5, 0.0],
                [0.0, 0.0, 0.0],
                [5.0, -5.0, 0.0],
            ]
        ],
        dtype=torch.float64,
    )
    labels = torch.tensor([[IGNORE_INDEX, 1, 2, IGNORE_INDEX]])

    actual = sequence_logps(logits, labels)
    expected = (
        F.log_softmax(logits[0, 0], dim=-1)[1]
        + F.log_softmax(logits[0, 1], dim=-1)[2]
    ).unsqueeze(0)

    torch.testing.assert_close(actual, expected)


def test_chunked_scores_and_gradients_match_dense_with_padding(monkeypatch) -> None:
    monkeypatch.setattr("secpo.loss._LOGP_SEQUENCE_CHUNK", 2)
    logits = torch.randn(2, 9, 13, dtype=torch.float64, requires_grad=True)
    labels = torch.tensor([
        [-100, -100, -100, 2, 1, -100, 2, 0, 5],
        [-100, -100, 4, 5, -100, -100, 4, -100, -100],
    ])
    targets = labels[:, 1:]
    mask = targets.ne(IGNORE_INDEX)
    full = F.log_softmax(logits[:, :-1], dim=-1)
    expected = full.gather(-1, targets.masked_fill(~mask, 0).unsqueeze(-1)).squeeze(-1)
    expected = expected.masked_fill(~mask, 0).sum(dim=-1)
    positions = mask.any(dim=0).nonzero(as_tuple=True)[0]
    for actual in (sequence_logps(logits, labels),
                   selected_sequence_logps(logits.index_select(1, positions), labels, positions)):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), logits)[0],
                                   torch.autograd.grad(expected.sum(), logits, retain_graph=True)[0],
                                   rtol=0, atol=0)


def test_frozen_scores_bound_vocabulary_buffers_and_preserve_causal_layout(monkeypatch):
    from secpo.loss import _token_logps

    normalize = F.log_softmax
    vocab, budget = 37, 37 * 4 * 3
    monkeypatch.setattr("secpo.loss._NO_GRAD_SOFTMAX_BYTES", budget)
    for dtype in (torch.float32, torch.bfloat16):
        raw = torch.randn(3, 10, vocab, dtype=dtype, requires_grad=True)
        for logits in (raw, raw[:, :-1]):
            ids = torch.arange(logits.shape[0] * logits.shape[1]).reshape(logits.shape[:2]) % vocab
            with torch.no_grad():
                expected = normalize(logits, dim=-1).gather(-1, ids.unsqueeze(-1)).squeeze(-1)
                sizes = []

                def observed(piece, dim):
                    sizes.append(piece.numel() * max(4, piece.element_size()))
                    return normalize(piece, dim)

                with monkeypatch.context() as patch:
                    patch.setattr(F, "log_softmax", observed)
                    actual = _token_logps(logits, ids)
                assert len(sizes) > 1 and max(sizes) <= budget
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_checkpointed_frozen_head_matches_exact_scores_gradients_and_rng(monkeypatch):
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM
    from secpo import trainer as training

    torch.manual_seed(7)
    v = 113
    model = get_peft_model(LlamaForCausalLM(LlamaConfig(vocab_size=v, hidden_size=16,
        intermediate_size=32, num_attention_heads=2, num_key_value_heads=2, num_hidden_layers=1)),
        LoraConfig(r=2, lora_alpha=4, lora_dropout=.25, target_modules=["q_proj", "v_proj"],
                   task_type=TaskType.CAUSAL_LM)).train()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.normal_(std=.02)
    ids = torch.arange(64).reshape(2, 32)
    labels = torch.full_like(ids, IGNORE_INDEX)
    labels[0, 4:20] = ids[0, 4:20]
    labels[1, 12:30] = ids[1, 12:30]
    kwargs = dict(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels,
                  selective_logits=True)
    params = [p for p in model.parameters() if p.requires_grad]
    for amp in (False, True):
        results = []
        for limit in (1 << 20, 1):
            monkeypatch.setattr(training, "_RECOMPUTE_HEAD_ELEMENTS", limit)
            saved = []
            def pack(t):
                if t.ndim == 3 and t.shape[-1] == v:
                    saved.append(t.numel())
                return t
            torch.manual_seed(42)
            with torch.autocast("cpu", enabled=amp, dtype=torch.bfloat16):
                with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
                    scores = training.model_sequence_logps(model, **kwargs)
                grads = torch.autograd.grad(scores.sum(), params)
            results.append((scores, grads, torch.random.get_rng_state(), saved))
        assert results[0][3] and not results[1][3]
        assert torch.equal(results[0][0], results[1][0])
        for before, after in zip(results[0][1], results[1][1], strict=True):
            assert torch.equal(before, after)
        assert torch.equal(results[0][2], results[1][2])

def test_pair_loss_weights_short_microbatches_by_their_pair_count():
    from types import SimpleNamespace
    from secpo.trainer import SecPOTrainer

    trainer = object.__new__(SecPOTrainer)
    trainer.args = SimpleNamespace(average_tokens_across_devices=False)
    p = torch.tensor(0.5, requires_grad=True)
    trainer.compute_secpo_output = lambda model, batch: SimpleNamespace(losses=p * batch["scores"])
    batches = [{"policy_chosen_labels": torch.zeros(n, 2), "scores": torch.tensor(scores)}
               for n, scores in [(2, [1., 2.]), (1, [8.])]]
    count = trainer._get_num_items_in_batch(batches, None)
    assert count == 3
    result = sum(trainer.compute_loss(None, b, num_items_in_batch=count) for b in batches)
    expected = (torch.cat([b["scores"] for b in batches]) * p).mean()
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(torch.autograd.grad(result, p)[0], torch.autograd.grad(expected, p)[0])


def test_dense_long_prompt_scores_skip_unlabeled_logits_but_preserve_reduction(monkeypatch):
    import secpo.loss as loss_module

    for dtype in (torch.float32, torch.bfloat16):
        logits = torch.randn(3, 121, 129, dtype=dtype, requires_grad=True)
        labels = torch.full((3, 121), IGNORE_INDEX)
        labels[0, 89:104] = torch.arange(15)
        labels[1, 93:105:2] = torch.arange(6)
        labels[2, 97:101] = torch.arange(4)
        monkeypatch.setattr(loss_module, "_TRIM_LOGITS_ELEMENTS", logits.numel() + 1)
        full = sequence_logps(logits, labels)
        full_grad, = torch.autograd.grad(full.sum(), logits)
        monkeypatch.setattr(loss_module, "_TRIM_LOGITS_ELEMENTS", 1)
        shapes = []
        original = loss_module._token_logps

        def logps(values, ids):
            shapes.append(values.shape)
            return original(values, ids)

        with monkeypatch.context() as wrapped:
            wrapped.setattr(loss_module, "_token_logps", logps)
            trimmed = sequence_logps(logits, labels)
        trimmed_grad, = torch.autograd.grad(trimmed.sum(), logits)
        assert shapes == [(3, 15, 129)]
        assert torch.equal(full, trimmed) and torch.equal(full_grad, trimmed_grad)


def test_supervised_frozen_head_preserves_native_loss_gradients_and_rng(tmp_path, monkeypatch):
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM, TrainingArguments
    from secpo import trainer as training

    torch.manual_seed(31)
    vocab = 113
    model = get_peft_model(LlamaForCausalLM(LlamaConfig(vocab_size=vocab, hidden_size=16,
        intermediate_size=32, num_attention_heads=2, num_key_value_heads=2, num_hidden_layers=1)),
        LoraConfig(r=2, lora_alpha=4, lora_dropout=.25, target_modules=["q_proj", "v_proj"],
                   task_type=TaskType.CAUSAL_LM)).train()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.normal_(std=.02)
    trainer = training.SelectiveSFTTrainer(model=model, args=TrainingArguments(
        output_dir=str(tmp_path), gradient_accumulation_steps=2, report_to=[]))
    ids = torch.arange(64).reshape(2, 32)
    labels = torch.full_like(ids, IGNORE_INDEX)
    labels[0, 7:27] = ids[0, 7:27]
    labels[1, 15:31] = ids[1, 15:31]
    inputs = dict(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels)
    params = [p for p in model.parameters() if p.requires_grad]
    for amp in (False, True):
        for count in (None, torch.tensor(83)):
            results = []
            for limit in (1 << 20, 1):
                monkeypatch.setattr(training, "_RECOMPUTE_HEAD_ELEMENTS", limit)
                saved = []

                def pack(tensor):
                    if tensor.shape == (2 * 24, vocab):
                        saved.append(tensor.numel())
                    return tensor

                torch.manual_seed(77)
                with torch.autocast("cpu", enabled=amp, dtype=torch.bfloat16):
                    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
                        loss = trainer.compute_loss(model, inputs, num_items_in_batch=count)
                    grads = torch.autograd.grad(loss, params)
                results.append((loss, grads, torch.random.get_rng_state(), saved))
            assert results[0][3] and not results[1][3]
            assert torch.equal(results[0][0], results[1][0])
            assert all(torch.equal(old, new) for old, new in zip(results[0][1], results[1][1], strict=True))
            assert torch.equal(results[0][2], results[1][2])


def test_trim_preserves_nonfinite_ignored_row_backward(monkeypatch):
    import secpo.loss as loss_module

    logits = torch.randn(1, 16, 19)
    logits[0, 0, 0] = float("nan")
    logits.requires_grad_()
    labels = torch.full((1, 16), IGNORE_INDEX)
    labels[0, -2:] = 1
    grads = []
    for limit in (logits.numel() + 1, 1):
        monkeypatch.setattr(loss_module, "_TRIM_LOGITS_ELEMENTS", limit)
        score = sequence_logps(logits, labels)
        grads.append(torch.autograd.grad(score.sum(), logits)[0])
    torch.testing.assert_close(grads[0], grads[1], rtol=0, atol=0, equal_nan=True)


def test_validation_reference_cache_invalidates_frozen_mutations_and_dtype_changes():
    from collections import OrderedDict
    from contextlib import nullcontext
    from secpo.trainer import SecPOTrainer

    class Policy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.adapter = torch.nn.Parameter(torch.tensor(1.))
            self.base_weight = torch.nn.Parameter(torch.tensor(2.), requires_grad=False)
            self.register_buffer("base_offset", torch.tensor(0.))

        def disable_adapter(self):
            return nullcontext()

    policy = Policy().eval()
    trainer = object.__new__(SecPOTrainer)
    trainer.cache_reference_eval = True
    trainer._eval_reference_scores = OrderedDict()
    inputs = {name + "_" + field: torch.ones(1, 2, dtype=torch.long)
              for name in ("policy_chosen", "policy_rejected", "reference_chosen", "reference_rejected")
              for field in ("input_ids", "attention_mask", "labels")}
    calls = []

    def forward(model, inputs, name):
        calls.append(name)
        return (model.base_weight + model.base_offset).reshape(1)

    trainer._forward_block = forward

    def score():
        return trainer._reference_scores(policy, inputs, trainer._reference_key(policy, inputs))[0]

    assert score().item() == score().item() == 2 and len(calls) == 2
    with torch.no_grad():
        policy.adapter.add_(1)
    assert score().item() == 2 and len(calls) == 2
    with torch.no_grad():
        policy.base_weight.add_(3)
    assert score().item() == 5 and len(calls) == 4
    policy.base_offset.fill_(1)
    assert score().item() == 6 and len(calls) == 6
    policy.to(torch.float64)
    assert score().dtype == torch.float64 and len(calls) == 8
