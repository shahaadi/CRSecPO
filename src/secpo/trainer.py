"""Hugging Face Trainer implementation of benign-reference SecPO."""

from __future__ import annotations

from collections import OrderedDict
from contextlib import AbstractContextManager
import hashlib
import math
from inspect import signature
from pathlib import Path
import statistics
import time
from typing import Any

import torch
from transformers import Trainer

from .constants import IGNORE_INDEX
from .loss import ALTERNATIVE_OBJECTIVES, SecPOLossOutput, alternative_loss, secpo_loss, selected_sequence_logps, sequence_logps


_FORWARD_NAMES = (
    "policy_chosen",
    "policy_rejected",
    "reference_chosen",
    "reference_rejected",
)


_BATCH_KEYS = frozenset(f"{name}_{field}" for name in _FORWARD_NAMES
                        for field in ("input_ids", "attention_mask", "labels"))
# Recomputing a frozen LM head is worthwhile for large, gradient-bearing
# response logits; smaller blocks use the standard single projection.
_RECOMPUTE_HEAD_ELEMENTS = 64 * 1024 * 1024


def _checkpoint_large_head(model, base, input_ids, attention_mask, labels, positions, *, supervised_loss=None):
    from peft import PeftModelForCausalLM
    from transformers import LlamaForCausalLM, LlamaModel
    from torch.utils.checkpoint import checkpoint

    head = getattr(base, "lm_head", None)
    if (type(model) not in (PeftModelForCausalLM, LlamaForCausalLM) or type(base) is not LlamaForCausalLM
            or type(base.model) is not LlamaModel or type(head) is not torch.nn.Linear
            or type(head.weight) is not torch.nn.Parameter or head.weight.requires_grad
            or head.bias is not None or input_ids.device.type not in {"cpu", "cuda"}
            or head.weight.device != input_ids.device or base.config.tie_word_embeddings
            or head.weight is base.get_input_embeddings().weight or getattr(base, "hf_device_map", None)
            or base.config.output_hidden_states or base.config.output_attentions or not base.config.return_dict):
        return None
    hooks = torch.nn.modules.module
    modules = (model, base, base.model, head)
    if (torch.compiler.is_compiling() or hooks._global_forward_hooks or hooks._global_forward_pre_hooks
            or hooks._global_backward_hooks or hooks._global_backward_pre_hooks
            or any(m._forward_hooks or m._forward_pre_hooks or m._backward_hooks or m._backward_pre_hooks
                   or getattr(m, "_hf_hook", None) or ("forward" in m.__dict__ and not hasattr(m, "_original_forward"))
                   for m in modules)):
        return None
    device = input_ids.device.type
    hidden = None
    amp_enabled, amp_dtype = False, None

    def capture(_module, _args, output):
        nonlocal hidden, amp_enabled, amp_dtype
        hidden = output.last_hidden_state
        amp_enabled = torch.is_autocast_enabled(device)
        amp_dtype = torch.get_autocast_dtype(device)

    with base.model.register_forward_hook(capture):
        # Preserve the normal decoder, PEFT context, and output dtype chosen
        # by the model wrapper, while skipping its now-deferred projection.
        kwargs = {"use_cache": False} if supervised_loss is None else {}
        outputs = model(input_ids=input_ids, attention_mask=attention_mask,
                        logits_to_keep=positions[:0], **kwargs)
    output_dtype = outputs.logits.dtype
    features = hidden[:, positions, :]

    def score(features):
        # Use the same projection shape, precision and padded reduction as the
        # regular selective forward. Only this deterministic head is replayed.
        with torch.autocast(device, enabled=amp_enabled, dtype=amp_dtype):
            logits = head(features)
            if supervised_loss is not None:
                return supervised_loss(logits)
        return selected_sequence_logps(logits.to(output_dtype), labels, positions)

    return checkpoint(score, features, use_reentrant=False, preserve_rng_state=False)


def _selective_llama(model):
    if getattr(getattr(model, "config", None), "model_type", None) != "llama":
        return None
    raw = model.get_base_model() if callable(getattr(model, "get_base_model", None)) else model
    return raw if "logits_to_keep" in signature(raw.forward).parameters else None


def _response_positions(labels):
    # A logit at position t predicts the label at t+1.
    return labels[:, 1:].ne(IGNORE_INDEX).any(dim=0).nonzero(as_tuple=True)[0]


class SelectiveSFTTrainer(Trainer):
    """Keep Hugging Face loss reduction and accumulation, projecting fewer logits."""

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        raw = _selective_llama(model)
        loss_function = getattr(raw, "loss_function", None)
        if (callable(loss_function) and "labels" in inputs and self.label_smoother is None
                and self.compute_loss_func is None and (not return_outputs or self.compute_metrics is None)
                and "shift_labels" in signature(loss_function).parameters):
            labels = inputs["labels"]
            positions = _response_positions(labels)
            if positions.numel():
                shifted = labels[:, 1:].index_select(1, positions).contiguous()
                vocab = getattr(getattr(raw, "config", None), "vocab_size", 0)
                if (not return_outputs and model.training and torch.is_grad_enabled()
                        and inputs.keys() == {"input_ids", "attention_mask", "labels"}
                        and labels.shape[0] * positions.numel() * vocab >= _RECOMPUTE_HEAD_ELEMENTS
                        and self.accelerator.num_processes == 1 and self.args.n_gpu <= 1):
                    from transformers.loss.loss_utils import ForCausalLMLoss
                    if loss_function is ForCausalLMLoss:
                        count = num_items_in_batch if self.model_accepts_loss_kwargs else None

                        def supervised_loss(logits):
                            return loss_function(logits=logits, labels=labels, vocab_size=vocab,
                                                 shift_labels=shifted, num_items_in_batch=count)

                        loss = _checkpoint_large_head(model, raw, inputs["input_ids"], inputs["attention_mask"],
                                                      labels, positions, supervised_loss=supervised_loss)
                        if loss is not None:
                            return loss
                inputs = {**inputs, "logits_to_keep": positions, "shift_labels": shifted}
        # In particular, leave model_accepts_loss_kwargs and num_items_in_batch
        # handling to Trainer rather than implementing our own denominator.
        return super().compute_loss(model, inputs, return_outputs=return_outputs,
                                    num_items_in_batch=num_items_in_batch)


def model_sequence_logps(
    model: torch.nn.Module,
    *,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    selective_logits: bool = False,
) -> torch.Tensor:
    """Run a causal-LM forward pass and sum response-token log-probabilities."""

    positions = None
    base = _selective_llama(model) if selective_logits else None
    if base is not None:
        positions = _response_positions(labels)
        if not positions.numel():
            raise ValueError("no response tokens to score")
        vocab = getattr(getattr(base, "config", None), "vocab_size", 0)
        if (model.training and torch.is_grad_enabled() and
                input_ids.shape[0] * positions.numel() * vocab >= _RECOMPUTE_HEAD_ELEMENTS):
            scores = _checkpoint_large_head(model, base, input_ids, attention_mask, labels, positions)
            if scores is not None:
                return scores
    options = {} if positions is None else {"logits_to_keep": positions}
    outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, **options)
    if not hasattr(outputs, "logits"):
        raise TypeError("the causal language model output must expose a logits tensor")
    if positions is not None:
        return selected_sequence_logps(outputs.logits, labels, positions)
    return sequence_logps(outputs.logits, labels)


def _adapter_disabled_context(model: torch.nn.Module) -> AbstractContextManager[Any]:
    """Find PEFT's adapter context through common distributed wrappers."""

    candidate: Any = model
    visited: set[int] = set()
    while candidate is not None and id(candidate) not in visited:
        visited.add(id(candidate))
        disable_adapter = getattr(candidate, "disable_adapter", None)
        if callable(disable_adapter):
            return disable_adapter()
        candidate = getattr(candidate, "module", None)
    raise TypeError(
        "SecPO requires a PEFT model exposing the disable_adapter() context manager"
    )


def _stateless_llama_reference(model):
    """Recognize frozen Llama references with no training randomness or rotary state updates."""
    from peft import LoraConfig, PeftModelForCausalLM
    from transformers import LlamaForCausalLM

    if type(model) is not PeftModelForCausalLM:
        return False
    base = model.get_base_model()
    if (type(base) is not LlamaForCausalLM or getattr(base, "is_quantized", False)
            or getattr(base.config, "_attn_implementation", None) not in {"eager", "sdpa"}
            or any(type(config) is not LoraConfig or config.bias != "none" or config.modules_to_save
                   for config in model.peft_config.values())):
        return False
    # Dynamic rotary embeddings can depend on earlier sequence lengths. The
    # built-in Llama attention is the base model's only source of dropout.
    rotary = getattr(base.model, "rotary_emb", None)
    return (getattr(rotary, "rope_type", None) in {"default", "llama3"}
            and all(getattr(layer.self_attn, "attention_dropout", None) == 0 for layer in base.model.layers)
            and all(not weight.requires_grad or "lora_" in name for name, weight in model.named_parameters()))


class SecPOTrainer(Trainer):
    """Train a PEFT policy against its clean-prompt, adapter-free reference.

    Policy forwards use the attacked prompt tensors. Reference forwards use
    separate clean-prompt tensors while the policy adapter is disabled. The
    same base weights therefore serve as the frozen reference without a second
    model copy.
    """

    def __init__(self, *args: Any, beta: float = 0.1,
                 cache_reference_eval: bool = False, policy_pair_batching=False,
                 benchmark_policy_pairs=False, policy_pair_max_tokens=4096, selective_logits=False,
                 eval_baseline_batch_size=None, eval_policy_pair_batching=False,
                 reference_first=False, objective=None, **kwargs: Any) -> None:
        if not isinstance(beta, (int, float)) or isinstance(beta, bool) or not math.isfinite(beta) or beta <= 0:
            raise ValueError(f"beta must be positive, got {beta!r}")
        if objective is not None and objective not in ALTERNATIVE_OBJECTIVES:
            raise ValueError(f"unknown objective: {objective!r}")
        self.objective = objective
        self.beta = float(beta)
        self.cache_reference_eval = cache_reference_eval
        self._eval_reference_scores = OrderedDict()
        self.policy_pair_batching = policy_pair_batching
        self.benchmark_policy_pairs = benchmark_policy_pairs
        self.policy_pair_max_tokens = policy_pair_max_tokens
        self.selective_logits = selective_logits
        self._policy_benchmarked = False
        self.eval_baseline_batch_size = eval_baseline_batch_size
        self.eval_policy_pair_batching = eval_policy_pair_batching
        self._eval_fast_verified = None
        self._eval_fused_verified = False
        super().__init__(*args, **kwargs)
        self._reference_first = reference_first and _stateless_llama_reference(self.model)
        self.model_accepts_loss_kwargs = True

    def _get_num_items_in_batch(self, batch_samples, device):
        if not batch_samples:
            return None
        count = sum(batch["policy_chosen_labels"].shape[0] for batch in batch_samples)
        if getattr(self.args, "average_tokens_across_devices", False) and self.accelerator.num_processes > 1:
            # Distributed gradients are averaged, so divide by the average
            # rank's pair count to obtain the global mean even on short batches.
            counts = self.accelerator.gather(torch.tensor([count], device=device))
            return counts.float().mean()
        return count

    @staticmethod
    def _validate_inputs(inputs: dict[str, Any]) -> None:
        expected = _BATCH_KEYS
        missing = expected - inputs.keys()
        if missing:
            raise ValueError(f"SecPO batch is missing tensors: {sorted(missing)}")
        unexpected = set(inputs) - expected
        if unexpected:
            raise ValueError(f"SecPO batch has unexpected entries: {sorted(unexpected)}")
        for name in expected:
            if not isinstance(inputs[name], torch.Tensor):
                raise TypeError(f"SecPO batch entry {name!r} must be a torch tensor")

    def _forward_block(
        self,
        model: torch.nn.Module,
        inputs: dict[str, torch.Tensor],
        name: str,
    ) -> torch.Tensor:
        return model_sequence_logps(
            model,
            input_ids=inputs[f"{name}_input_ids"],
            attention_mask=inputs[f"{name}_attention_mask"],
            labels=inputs[f"{name}_labels"],
            selective_logits=getattr(self, "selective_logits", False),
        )

    def _policy_batch_is_eligible(self, inputs, *, max_tokens=None):
        size, chosen = inputs["policy_chosen_input_ids"].shape
        rejected = inputs["policy_rejected_input_ids"].shape[1]
        width = max(chosen, rejected)
        budget = self.policy_pair_max_tokens if max_tokens is None else max_tokens
        return 2 * size * width <= budget and 10 * width <= 6 * (chosen + rejected)

    def _separate_policy_scores(self, model, inputs):
        return tuple(self._forward_block(model, inputs, name) for name in ("policy_chosen", "policy_rejected"))

    def _batched_policy_scores(self, model, inputs):
        from torch.nn.functional import pad

        halves = ("policy_chosen", "policy_rejected")
        width = max(inputs[f"{name}_input_ids"].shape[1] for name in halves)
        fields = {}
        for field, fill in (("input_ids", 0), ("attention_mask", 0), ("labels", -100)):
            tensors = [inputs[f"{name}_{field}"] for name in halves]
            fields[field] = torch.cat([tensor if tensor.shape[1] == width else
                                       pad(tensor, (0, width - tensor.shape[1]), value=fill)
                                       for tensor in tensors], dim=0)
        chosen_count = inputs["policy_chosen_input_ids"].shape[0]
        totals = model_sequence_logps(model, **fields, selective_logits=getattr(self, "selective_logits", False))
        return totals[:chosen_count], totals[chosen_count:]

    def _benchmark_policy_scores(self, model, inputs):
        from .crsecpo.json_io import atomic_write_json

        device = inputs["policy_chosen_input_ids"].device
        if device.type != "cuda":
            return
        self._policy_benchmarked = True
        path = Path(self.args.output_dir) / "policy_forward_benchmark.json"
        if path.is_file():
            return

        def measure(forward):
            durations, peaks = [], []
            try:
                for step in range(4):
                    torch.cuda.synchronize(device)
                    start_memory = torch.cuda.memory_allocated(device)
                    torch.cuda.reset_peak_memory_stats(device)
                    started = time.perf_counter()
                    outputs = forward(model, inputs)
                    torch.cuda.synchronize(device)
                    if step:
                        durations.append(time.perf_counter() - started)
                        peaks.append(torch.cuda.max_memory_allocated(device) - start_memory)
                    del outputs
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                return {"oom": True}
            return {"median_seconds": statistics.median(durations), "peak_extra_bytes": max(peaks)}

        # Keep measurement forward-only and preserve the real training RNG state.
        report = {"device": torch.cuda.get_device_name(device), "forward_only": True,
                  "chosen_shape": list(inputs["policy_chosen_input_ids"].shape),
                  "rejected_shape": list(inputs["policy_rejected_input_ids"].shape)}
        for name, forward in (("separate", self._separate_policy_scores), ("batched", self._batched_policy_scores)):
            with torch.random.fork_rng(devices=[device]):
                report[name] = measure(forward)
        atomic_write_json(path, report)

    def _policy_scores(self, model, inputs):
        enabled = getattr(self, "policy_pair_batching", False)
        benchmark = getattr(self, "benchmark_policy_pairs", False)
        if (enabled or benchmark) and self._policy_batch_is_eligible(inputs):
            if benchmark and model.training and not self._policy_benchmarked:
                self._benchmark_policy_scores(model, inputs)
            if enabled:
                return self._batched_policy_scores(model, inputs)
        return self._separate_policy_scores(model, inputs)

    def _reference_scores(self, model, inputs, reference_key):
        cache = self._eval_reference_scores if reference_key is not None else None
        if cache is not None and reference_key in cache:
            cache.move_to_end(reference_key)
            return cache[reference_key]

        with torch.no_grad(), _adapter_disabled_context(model):
            chosen = self._forward_block(model, inputs, "reference_chosen")
            rejected = self._forward_block(model, inputs, "reference_rejected")
        if cache is not None:
            cache[reference_key] = tuple(score.detach().cpu().clone() for score in (chosen, rejected))
            if len(cache) > 2048:
                cache.popitem(last=False)
        return chosen, rejected

    def compute_secpo_output(
        self,
        model: torch.nn.Module,
        inputs: dict[str, torch.Tensor],
        *,
        reference_key=None,
        eval_fuse=None,
    ) -> SecPOLossOutput:
        """Compute unreduced loss and rewards for one already-collated batch."""

        self._validate_inputs(inputs)

        # Longer reference prompts can require substantial temporary activations.
        # Finish them before either policy autograd graph enters memory.
        objective = getattr(self, "objective", None)
        reference = (None, None) if objective == "simpo" else None
        if reference is None and model.training and getattr(self, "_reference_first", False):
            reference = self._reference_scores(model, inputs, reference_key)
        if eval_fuse is None:
            scores = self._policy_scores(model, inputs)
        elif eval_fuse and self._policy_batch_is_eligible(inputs, max_tokens=max(8192, self.policy_pair_max_tokens)):
            scores = self._batched_policy_scores(model, inputs)
        else:
            scores = self._separate_policy_scores(model, inputs)
        policy_chosen_logps, policy_rejected_logps = scores
        if reference is None:
            reference = self._reference_scores(model, inputs, reference_key)
        if objective is not None:
            # Shifted labels: the first position is never a prediction target.
            counts = {side: (inputs[f"policy_{side}_labels"][:, 1:] != IGNORE_INDEX).sum(1).to(policy_chosen_logps.device)
                      for side in ("chosen", "rejected")}
            return alternative_loss(objective, policy_chosen_logps, policy_rejected_logps, *reference, beta=self.beta,
                                    chosen_tokens=counts["chosen"], rejected_tokens=counts["rejected"])
        return secpo_loss(
            policy_chosen_logps,
            policy_rejected_logps,
            *reference,
            beta=self.beta,
        )

    def compute_loss(
        self,
        model: torch.nn.Module,
        inputs: dict[str, torch.Tensor],
        return_outputs: bool = False,
        num_items_in_batch: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Return the mean sigmoid SecPO loss for ``transformers.Trainer``."""

        output = self.compute_secpo_output(model, inputs)
        loss = output.losses.mean() if num_items_in_batch is None else output.losses.sum() / num_items_in_batch
        if not return_outputs:
            return loss
        return loss, {
            "logits": output.logits.detach(),
            "chosen_rewards": output.chosen_rewards,
            "rejected_rewards": output.rejected_rewards,
        }

    def _reference_key(self, model, inputs):
        # Matching the complete padded batch preserves the original reference
        # kernels and numerical reduction, not just the unpadded token lengths.
        if not self.cache_reference_eval or model.training:
            return None
        # Loading a different base state or casting it in place keeps the
        # Python model identity. Reuse reference scores only for the same
        # frozen weights and buffers. Adapter-only updates remain cacheable.
        frozen = [tensor for tensor in model.parameters() if not tensor.requires_grad]
        frozen.extend(model.buffers())
        if any(t.is_inference() or t.is_meta or t.is_nested or t.layout != torch.strided for t in frozen):
            return None  # Reuse requires versioned, materialized storage.
        state = (id(model), getattr(self, "selective_logits", False), torch.get_float32_matmul_precision(),
                 tuple((id(t), t._version, t.dtype, t.device, t.data_ptr()) for t in frozen))
        if getattr(self, "_cached_reference_state", None) != state:
            self._eval_reference_scores.clear()
            self._cached_reference_state = state
        self._validate_inputs(inputs)
        fingerprint = hashlib.sha256()
        for kind in ("reference_chosen", "reference_rejected"):
            for field in ("input_ids", "attention_mask", "labels"):
                tensor = inputs[f"{kind}_{field}"].detach().cpu().contiguous()
                fingerprint.update(f"{tensor.dtype}:{tuple(tensor.shape)}:".encode())
                fingerprint.update(tensor.numpy())
        parameter = next(model.parameters())
        device = parameter.device
        return (id(model), device, parameter.dtype, torch.is_autocast_enabled(device.type),
                torch.get_autocast_dtype(device.type), fingerprint.digest())

    def evaluation_loop(self, *args, **kwargs):
        self._eval_fast_verified = None
        self._eval_fused_verified = False
        return super().evaluation_loop(*args, **kwargs)

    def _eval_scores(self, model, inputs, *, fuse):
        key = self._reference_key(model, inputs)
        output = self.compute_secpo_output(model, self._prepare_inputs(inputs), reference_key=key, eval_fuse=fuse)
        return output.losses, output.chosen_rewards - output.rejected_rewards

    def _eval_baseline_scores(self, model, inputs, batch_size):
        rows = len(inputs["policy_chosen_input_ids"])
        losses, margins = [], []
        for start in range(0, rows, batch_size):
            stop = start + batch_size
            chunk = {}
            for name in _FORWARD_NAMES:
                # CRSecPO collates with right padding to the longest row in
                # each logical batch. Recover exactly that original shape.
                width = int(inputs[f"{name}_attention_mask"][start:stop].sum(dim=1).max().item())
                for field in ("input_ids", "attention_mask", "labels"):
                    key = f"{name}_{field}"
                    chunk[key] = inputs[key][start:stop, :width].contiguous()
            loss, margin = self._eval_scores(model, chunk, fuse=False)
            losses.append(loss)
            margins.append(margin)
        return torch.cat(losses), torch.cat(margins)

    def _eval_fast_scores(self, model, inputs, baseline_size):
        if self._eval_fast_verified is False:
            return self._eval_baseline_scores(model, inputs, baseline_size)
        use_fusion = self.eval_policy_pair_batching and self._policy_batch_is_eligible(
            inputs, max_tokens=max(8192, self.policy_pair_max_tokens))
        try:
            fast = self._eval_scores(model, inputs, fuse=use_fusion)
        except torch.OutOfMemoryError:
            # Drop the failed frame before releasing CUDA cache and retrying.
            fast = None
        if fast is None:
            torch.cuda.empty_cache()
            self._eval_fast_verified = False
            return self._eval_baseline_scores(model, inputs, baseline_size)
        if self._eval_fast_verified is None or (use_fusion and not self._eval_fused_verified):
            baseline = self._eval_baseline_scores(model, inputs, baseline_size)
            self._eval_fast_verified = (
                all(torch.allclose(expected, found, atol=2e-3, rtol=1e-3)
                    for expected, found in zip(baseline, fast, strict=True))
                and torch.equal(baseline[1] > 0, fast[1] > 0)
            )
            if use_fusion:
                self._eval_fused_verified = self._eval_fast_verified
            return baseline
        # Close calls are the ones most likely to flip the preference metric.
        if bool((~torch.isfinite(fast[0]) | ~torch.isfinite(fast[1]) | (fast[1].abs() <= 2e-3)).any()):
            return self._eval_baseline_scores(model, inputs, baseline_size)
        return fast

    def _validation_scores(self, model, inputs):
        baseline_size = getattr(self, "eval_baseline_batch_size", None)
        if baseline_size is not None and not model.training:
            return self._eval_fast_scores(model, inputs, baseline_size)
        return self._eval_scores(model, inputs, fuse=None)

    def prediction_step(
        self,
        model: torch.nn.Module,
        inputs: dict[str, torch.Tensor],
        prediction_loss_only: bool,
        ignore_keys: Any = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Evaluate one validation batch for best-checkpoint selection.

        Reports the mean SecPO loss and, per example, the implicit reward margin
        ``chosen_reward - rejected_reward``. A positive margin means the policy
        ranks the safe (chosen) response above the unsafe (rejected) one, as the
        objective intends; :func:`secpo_preference_metrics` turns the batch of
        margins into an interpretable preference accuracy. No tokens are
        generated: both fixed responses are scored under the current policy.
        """

        with torch.no_grad():
            losses, margins = self._validation_scores(model, inputs)
            loss = losses.mean().detach()
        if prediction_loss_only:
            return (loss, None, None)
        margins = margins.detach()
        return (loss, margins, torch.ones_like(margins))


def secpo_preference_metrics(eval_prediction: Any) -> dict[str, float]:
    """Validation metrics for SecPO: preference accuracy and mean reward margin.

    ``preference_accuracy`` is the fraction of held-out pairs whose implicit
    reward margin is positive -- i.e. where the policy prefers the safe response.
    It is less sensitive than eval loss to the absolute scale of the margin
    (which the sigmoid objective can keep inflating), so it is the more reliable
    quantity to select the best checkpoint on (greater is better).
    """

    import numpy as np

    margins = np.asarray(eval_prediction.predictions).reshape(-1).astype("float64")
    if margins.size == 0:
        return {"preference_accuracy": 0.0, "reward_margin": 0.0}
    return {
        "preference_accuracy": float((margins > 0.0).mean()),
        "reward_margin": float(margins.mean()),
    }
