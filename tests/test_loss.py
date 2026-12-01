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
