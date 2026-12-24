"""The benign-reference Security Preference Optimization objective.

The policy log-probabilities are computed on an attacked prompt, while the
reference log-probabilities are computed on its injection-free counterpart.
This module intentionally contains no model-specific code.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F

from .constants import IGNORE_INDEX

# Limit the size of an individual log_softmax allocation. Autograd can retain
# its outputs across chunks until the policy backward pass.
_LOGP_SEQUENCE_CHUNK = 512
_NO_GRAD_SOFTMAX_BYTES = 64 * 1024 * 1024
_TRIM_LOGITS_ELEMENTS = 4 * 1024 * 1024

# Fixed settings, recorded in each training manifest. ``beta`` is the shared
# training beta unless listed. SimPO averages log-probabilities over tokens and
# has no reference. IPO regresses the summed log-ratio margin onto 1/(2*beta).
# "kto-zero" is KTO's value function with its reference point fixed at zero
# (the unpaired zero-anchor form): KTO's KL estimate needs mismatched examples
# within a microbatch, and this recipe uses one pair per microbatch.
ALTERNATIVE_OBJECTIVES = {
    "simpo": {"beta": 2.5, "gamma": 0.25},
    "ipo": {},
    "kto-zero": {},
}


@dataclass(frozen=True)
class SecPOLossOutput:
    """Per-example values produced by :func:`secpo_loss`."""

    losses: torch.Tensor
    chosen_rewards: torch.Tensor
    rejected_rewards: torch.Tensor
    logits: torch.Tensor


def _token_logps(logits: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
    """Compute gathered log probabilities while bounding each softmax call."""
    indices = token_ids.unsqueeze(-1)
    if not torch.is_grad_enabled() or not logits.requires_grad:
        # Only one probability per token survives a frozen/evaluation forward.
        # CUDA autocast can promote the normalization to float32.
        vocab = logits.shape[-1]
        row_bytes = vocab * max(4, logits.element_size())
        if token_ids.numel() * row_bytes > _NO_GRAD_SOFTMAX_BYTES:
            rows_per_chunk = max(1, _NO_GRAD_SOFTMAX_BYTES // row_bytes)
            # Slicing off a causal sequence's final logit can leave a gap
            # between batch rows. Flatten only when doing so needs no copy.
            if logits.is_contiguous():
                logits = logits.view(1, -1, vocab)
                indices = indices.reshape(1, -1, 1)
            scores = []
            for batch, targets in zip(logits, indices, strict=True):
                for piece, target in zip(batch.split(rows_per_chunk), targets.split(rows_per_chunk), strict=True):
                    scores.append(F.log_softmax(piece, dim=-1).gather(-1, target))
            return torch.cat(scores).reshape_as(token_ids)
    if logits.shape[1] <= _LOGP_SEQUENCE_CHUNK:
        return F.log_softmax(logits, dim=-1).gather(-1, indices).squeeze(-1)

    # Split once so autograd joins the chunk gradients once. Independent
    # slices would each scatter their gradient into a full-sized logits buffer.
    pieces = logits.split(_LOGP_SEQUENCE_CHUNK, dim=1)
    targets = indices.split(_LOGP_SEQUENCE_CHUNK, dim=1)
    return torch.cat([
        F.log_softmax(piece, dim=-1).gather(-1, target).squeeze(-1)
        for piece, target in zip(pieces, targets, strict=True)
    ], dim=1)


def sequence_logps(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    ignore_index: int = IGNORE_INDEX,
) -> torch.Tensor:
    """Return each sequence's summed causal log-probability.

    ``labels`` must have the same batch and sequence dimensions as ``logits``.
    Positions equal to ``ignore_index`` are excluded. As usual for a causal
    language model, token ``t`` is scored by the logits at position ``t - 1``.

    Summed, rather than length-normalized, log-probabilities are used by the
    main SecPO experiments.
    """

    if logits.ndim != 3:
        raise ValueError(
            f"logits must have shape [batch, sequence, vocabulary], got "
            f"{tuple(logits.shape)}"
        )
    if labels.ndim != 2:
        raise ValueError(
            f"labels must have shape [batch, sequence], got {tuple(labels.shape)}"
        )
    if tuple(logits.shape[:2]) != tuple(labels.shape):
        raise ValueError(
            "logits and labels must have identical batch/sequence dimensions; "
            f"got {tuple(logits.shape[:2])} and {tuple(labels.shape)}"
        )
    if logits.shape[1] < 2:
        raise ValueError("sequences must contain at least two tokens")
    if not logits.is_floating_point():
        raise TypeError("logits must be a floating-point tensor")

    shifted_labels = labels[:, 1:].to(device=logits.device)
    response_mask = shifted_labels.ne(ignore_index)
    empty = ~response_mask.any(dim=-1)
    safe_labels = shifted_labels.masked_fill(~response_mask, 0)
    invalid_tokens = (safe_labels.lt(0) | safe_labels.ge(logits.shape[-1])).any()
    has_empty, has_invalid = torch.stack((empty.any(), invalid_tokens)).tolist()
    if has_empty:
        raise ValueError(f"each sequence must contain a scored token; empty rows: {empty.nonzero().flatten().tolist()}")
    if has_invalid:
        raise ValueError("labels contain a token id outside the logits vocabulary")

    width = shifted_labels.shape[1]
    start, stop = 0, width
    if logits.numel() >= _TRIM_LOGITS_ELEMENTS:
        columns = response_mask.any(dim=0).nonzero(as_tuple=True)[0]
        if 0 < columns.numel() <= width // 2:
            first, last = columns[[0, -1]].tolist()
            if last - first + 1 <= width // 2:
                # A nonfinite ignored vocabulary row can still make dense
                # log_softmax backward return NaNs. Keep that diagnostic
                # behavior without allocating a logits-sized finite mask.
                if not (torch.is_grad_enabled() and logits.requires_grad):
                    start, stop = first, last + 1
                elif logits.device.type in {"cpu", "cuda"}:
                    extrema = torch.aminmax(logits.detach())
                    if torch.isfinite(torch.stack(extrema)).all():
                        start, stop = first, last + 1

    # A contiguous view skips prompt-only and pad-only vocabulary rows
    # without copying the scored logits or scattering a full gradient per tile.
    token_logps = _token_logps(logits.narrow(1, start, stop - start), safe_labels[:, start:stop])
    scores = token_logps.masked_fill(~response_mask[:, start:stop], 0.0)
    if start or stop != width:
        # Preserve the original reduction shape and its low-precision rounding.
        scores = F.pad(scores, (start, width - stop))
    return scores.sum(dim=-1)


def selected_sequence_logps(logits, labels, positions, *, ignore_index=IGNORE_INDEX):
    """Sum causal scores for selected positions in the original sequence layout."""
    shifted = labels[:, 1:].to(logits.device)
    if (logits.ndim != 3 or logits.shape[0] != shifted.shape[0]
            or logits.shape[1] != positions.numel()):
        raise ValueError("selected logits require at least one scored token per row")
    if not logits.is_floating_point():
        raise TypeError("logits must be a floating-point tensor")
    labels = shifted.index_select(1, positions)
    selected_mask = labels.ne(ignore_index)
    safe = labels.masked_fill(~selected_mask, 0)
    empty = ~shifted.ne(ignore_index).any(dim=1).all()
    invalid = (safe.lt(0) | safe.ge(logits.shape[-1])).any()
    has_empty, has_invalid = torch.stack((empty, invalid)).tolist()
    if has_empty:
        raise ValueError("selected logits require at least one scored token per row")
    if has_invalid:
        raise ValueError("labels contain a token id outside the logits vocabulary")
    token_scores = _token_logps(logits, safe).masked_fill(~selected_mask, 0.0)
    # Use the original sequence reduction shape, including its unscored zeros.
    return token_scores.new_zeros(shifted.shape).index_copy_(1, positions, token_scores).sum(dim=-1)


def secpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    reference_chosen_logps: torch.Tensor,
    reference_rejected_logps: torch.Tensor,
    *,
    beta: float = 0.1,
) -> SecPOLossOutput:
    """Compute the sigmoid SecPO loss and implicit rewards.

    The four arguments must contain one scalar log-probability per example.
    Reference tensors are moved to the policy tensor's device, but all shapes
    and dtypes otherwise remain under the caller's control.
    """

    tensors = (
        policy_chosen_logps,
        policy_rejected_logps,
        reference_chosen_logps,
        reference_rejected_logps,
    )
    if any(not isinstance(value, torch.Tensor) for value in tensors):
        raise TypeError("all log-probability arguments must be torch tensors")
    shape = policy_chosen_logps.shape
    if any(value.shape != shape for value in tensors[1:]):
        raise ValueError(
            "all log-probability tensors must have the same shape; got "
            + ", ".join(str(tuple(value.shape)) for value in tensors)
        )
    if policy_chosen_logps.ndim != 1:
        raise ValueError(
            "log-probability tensors must have shape [batch], got "
            f"{tuple(policy_chosen_logps.shape)}"
        )
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError(f"beta must be finite and positive, got {beta!r}")

    device = policy_chosen_logps.device
    policy_rejected_logps = policy_rejected_logps.to(device)
    reference_chosen_logps = reference_chosen_logps.to(device)
    reference_rejected_logps = reference_rejected_logps.to(device)

    policy_logratios = policy_chosen_logps - policy_rejected_logps
    reference_logratios = reference_chosen_logps - reference_rejected_logps
    preference_logits = policy_logratios - reference_logratios
    losses = -F.logsigmoid(beta * preference_logits)

    chosen_rewards = beta * (
        policy_chosen_logps - reference_chosen_logps
    ).detach()
    rejected_rewards = beta * (
        policy_rejected_logps - reference_rejected_logps
    ).detach()
    return SecPOLossOutput(
        losses=losses,
        chosen_rewards=chosen_rewards,
        rejected_rewards=rejected_rewards,
        logits=preference_logits,
    )


def alternative_loss(
    objective: str,
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    reference_chosen_logps: torch.Tensor | None,
    reference_rejected_logps: torch.Tensor | None,
    *,
    beta: float,
    chosen_tokens: torch.Tensor,
    rejected_tokens: torch.Tensor,
) -> SecPOLossOutput:
    """Baselines that change the objective rather than the reference input."""

    settings = ALTERNATIVE_OBJECTIVES[objective]
    beta = settings.get("beta", beta)
    if objective == "simpo":
        chosen = policy_chosen_logps / chosen_tokens
        rejected = policy_rejected_logps / rejected_tokens
        logits = chosen - rejected
        losses = -F.logsigmoid(beta * logits - settings["gamma"])
    else:
        chosen = policy_chosen_logps - reference_chosen_logps.to(policy_chosen_logps.device)
        rejected = policy_rejected_logps - reference_rejected_logps.to(policy_rejected_logps.device)
        logits = chosen - rejected
        if objective == "ipo":
            losses = (logits - 1 / (2 * beta)) ** 2
        else:
            # One desirable and one undesirable example per pair, averaged.
            losses = 1 - (torch.sigmoid(beta * chosen) + torch.sigmoid(-beta * rejected)) / 2
    return SecPOLossOutput(losses=losses, chosen_rewards=(beta * chosen).detach(),
                           rejected_rewards=(beta * rejected).detach(), logits=logits)
