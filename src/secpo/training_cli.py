"""Shared JSON configuration and model loading for CRSecPO."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, fields
import json
import math
import os
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any

# Keep the release self-contained and local-only with respect to experiment
# reporting. Model files may still be downloaded from the model hub.
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["DISABLE_TELEMETRY"] = "1"

from .crsecpo.inference import ModelSpec

if TYPE_CHECKING:
    import torch
    from transformers import TrainingArguments


@dataclass(frozen=True)
class SecPOTrainingConfig:
    """Strict schema for a released main-experiment JSON configuration."""

    model_name_or_path: str
    model_revision: str
    data_file: str
    output_dir: str
    beta: float
    max_length: int
    learning_rate: float
    num_train_epochs: float
    per_device_train_batch_size: int
    gradient_accumulation_steps: int
    warmup_ratio: float
    bf16: bool
    gradient_checkpointing: bool
    gradient_checkpointing_use_reentrant: bool
    lora_r: int
    lora_alpha: float
    lora_dropout: float
    lora_target_modules: tuple[str, ...]
    logging_steps: int
    save_strategy: str
    report_to: str
    save_steps: int = 500
    save_total_limit: int | None = None
    # Validation-based checkpoint selection. Defaults keep the historical
    # single-split behaviour (no evaluation, final checkpoint kept).
    eval_data_file: str | None = None
    validation_candidates_file: str | None = None
    reference_control: dict[str, str] | None = None
    validation_judge_config: dict[str, Any] | None = None
    validation_judge_steps: int = 0
    validation_judge_batch_size: int = 32
    validation_generation_batch_size: int = 1
    validation_verify_batching: bool = False
    validation_length_bucketing: bool = False
    validation_adaptive_batching: bool = False
    eval_strategy: str = "no"
    eval_steps: int = 500
    per_device_eval_batch_size: int | None = None
    preference_eval_batch_size: int | None = None
    eval_policy_pair_batching: bool = False
    load_best_model_at_end: bool = False
    metric_for_best_model: str = "eval_loss"
    greater_is_better: bool = False
    max_prompt_length: int | None = None
    seed: int = 42
    data_seed: int | None = None
    policy_pair_batching: bool = False
    policy_pair_benchmark: bool = False
    policy_pair_max_tokens: int = 4096
    selective_policy_logits: bool = False
    dataloader_drop_last: bool = False
    max_steps: int = -1
    attn_implementation: str | None = None
    torch_dtype: str = "bfloat16"
    optim: str = "adamw_torch"
    lr_scheduler_type: str = "linear"
    max_grad_norm: float = 1.0
    ddp_find_unused_parameters: bool = False
    append_eos: bool = True
    trust_remote_code: bool = False
    online_exchange_dir: str | None = None
    online_timeout_seconds: float = 1800.0
    online_poll_seconds: float = 1.0
    online_retain_files: bool = False
    tokenizer_id: str | None = None
    tokenizer_revision: str | None = None


_REQUIRED_CONFIG_FIELDS = frozenset(
    {
        "model_name_or_path",
        "model_revision",
        "data_file",
        "output_dir",
        "beta",
        "max_length",
        "learning_rate",
        "num_train_epochs",
        "per_device_train_batch_size",
        "gradient_accumulation_steps",
        "warmup_ratio",
        "bf16",
        "gradient_checkpointing",
        "gradient_checkpointing_use_reentrant",
        "lora_r",
        "lora_alpha",
        "lora_dropout",
        "lora_target_modules",
        "logging_steps",
        "save_strategy",
        "report_to",
    }
)


def _positive_int(name: str, value: Any, *, minimum: int = 1) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")


def _finite_number(
    name: str,
    value: Any,
    *,
    lower: float,
    upper: float | None = None,
    lower_inclusive: bool = False,
) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    number = float(value)
    lower_ok = number >= lower if lower_inclusive else number > lower
    upper_ok = upper is None or number <= upper
    if not math.isfinite(number) or not lower_ok or not upper_ok:
        interval = f"{'[' if lower_inclusive else '('}{lower}, "
        interval += f"{upper if upper is not None else 'infinity'}]"
        raise ValueError(f"{name} must be in {interval}, got {value!r}")


def _public_model_id(value: Any, name: str = "model_name_or_path") -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty public model id")
    value = value.strip()
    path = Path(value)
    if path.is_absolute() or value.startswith((".", "~")) or path.exists():
        raise ValueError(
            f"{name} must be a public model id, not a local path"
        )
    pieces = value.split("/")
    if len(pieces) != 2 or any(not piece for piece in pieces):
        raise ValueError(
            f"{name} must use the public 'organization/model' form"
        )
    return value


def _immutable_model_revision(value: Any, name: str = "model_revision") -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{40}", value) is None:
        raise ValueError(
            f"{name} must be a lowercase 40-character commit digest"
        )
    return value


def _validate_online_checkpoint_publication(config: SecPOTrainingConfig) -> None:
    """Require a loadable current-policy adapter after every optimizer step."""

    if config.online_exchange_dir is None:
        return
    if config.save_strategy != "steps" or config.save_steps != 1:
        raise ValueError(
            "online current-policy training requires save_strategy='steps' "
            "and save_steps=1 so every optimizer step publishes a PEFT "
            "checkpoint for the attack worker"
        )


def parse_training_config(raw: dict[str, Any]) -> SecPOTrainingConfig:
    """Validate a decoded configuration object and return its typed form."""

    if not isinstance(raw, dict):
        raise ValueError("the training configuration must be a JSON object")
    allowed = {field.name for field in fields(SecPOTrainingConfig)}
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"unknown training configuration keys: {sorted(unknown)}")
    missing = _REQUIRED_CONFIG_FIELDS - set(raw)
    if missing:
        raise ValueError(
            f"missing required training configuration keys: {sorted(missing)}"
        )

    values = dict(raw)
    values["model_name_or_path"] = _public_model_id(values["model_name_or_path"])
    values["model_revision"] = _immutable_model_revision(values["model_revision"])
    if values.get("tokenizer_id") is not None:
        values["tokenizer_id"] = _public_model_id(values["tokenizer_id"], "tokenizer_id")
    if values.get("tokenizer_revision") is not None:
        values["tokenizer_revision"] = _immutable_model_revision(values["tokenizer_revision"], "tokenizer_revision")
    for name in ("data_file", "output_dir"):
        if not isinstance(values[name], str) or not values[name].strip():
            raise ValueError(f"{name} must be a non-empty string")
        values[name] = values[name].strip()

    _finite_number("beta", values["beta"], lower=0.0)
    _positive_int("max_length", values["max_length"], minimum=2)
    _finite_number("learning_rate", values["learning_rate"], lower=0.0)
    _finite_number("num_train_epochs", values["num_train_epochs"], lower=0.0)
    _positive_int(
        "per_device_train_batch_size",
        values["per_device_train_batch_size"],
    )
    _positive_int(
        "gradient_accumulation_steps",
        values["gradient_accumulation_steps"],
    )
    _finite_number(
        "warmup_ratio",
        values["warmup_ratio"],
        lower=0.0,
        upper=1.0,
        lower_inclusive=True,
    )

    for name in (
        "bf16",
        "gradient_checkpointing",
        "gradient_checkpointing_use_reentrant",
        "ddp_find_unused_parameters",
        "append_eos",
        "trust_remote_code",
        "online_retain_files",
        "dataloader_drop_last",
        "policy_pair_batching",
        "policy_pair_benchmark",
        "selective_policy_logits",
        "validation_verify_batching",
        "validation_length_bucketing",
        "validation_adaptive_batching",
        "eval_policy_pair_batching",
    ):
        if name in values and type(values[name]) is not bool:
            raise ValueError(f"{name} must be a boolean")

    if "policy_pair_max_tokens" in values:
        _positive_int("policy_pair_max_tokens", values["policy_pair_max_tokens"])
    _positive_int("lora_r", values["lora_r"])
    _finite_number("lora_alpha", values["lora_alpha"], lower=0.0)
    _finite_number(
        "lora_dropout",
        values["lora_dropout"],
        lower=0.0,
        upper=1.0,
        lower_inclusive=True,
    )
    modules = values["lora_target_modules"]
    if (
        not isinstance(modules, list)
        or not modules
        or any(not isinstance(name, str) or not name.strip() for name in modules)
    ):
        raise ValueError("lora_target_modules must be a non-empty list of strings")
    normalized_modules = tuple(name.strip() for name in modules)
    if len(set(normalized_modules)) != len(normalized_modules):
        raise ValueError("lora_target_modules must not contain duplicates")
    values["lora_target_modules"] = normalized_modules

    _positive_int("logging_steps", values["logging_steps"])
    if values["save_strategy"] not in {"no", "steps", "epoch"}:
        raise ValueError("save_strategy must be one of: no, steps, epoch")
    if "save_steps" in values:
        _positive_int("save_steps", values["save_steps"])
    if values.get("save_total_limit") is not None:
        _positive_int("save_total_limit", values["save_total_limit"])

    if values.get("eval_data_file") is not None:
        if not isinstance(values["eval_data_file"], str) or not values["eval_data_file"].strip():
            raise ValueError("eval_data_file must be a non-empty string or null")
        values["eval_data_file"] = values["eval_data_file"].strip()
    if "validation_judge_steps" in values:
        _positive_int("validation_judge_steps", values["validation_judge_steps"], minimum=0)
    for name in ("validation_judge_batch_size", "validation_generation_batch_size"):
        if name in values:
            _positive_int(name, values[name])
    candidates = values.get("validation_candidates_file")
    if candidates is not None and (not isinstance(candidates, str) or not candidates.strip()):
        raise ValueError("validation_candidates_file must be a nonempty path")
    if (control := values.get("reference_control")) is not None:
        # Historical controls predate the explicit corpus field and always used v2.
        if (not isinstance(control, dict)
                or control.keys() - {"pair_variant"} != {"variant", "train_sha256", "validation_sha256"}
                or control.get("pair_variant", "v2") not in ("v0", "v2", "g2")
                or control["variant"] not in (("g0", "g1", "g3") if control.get("pair_variant") == "g2"
                                              else ("v0", "v1", "v2", "v3", "v4", "E-DPO"))
                or (control["variant"] == "E-DPO" and control.get("pair_variant") != "v0")
                or control["variant"] == control.get("pair_variant", "v2")
                or any(not isinstance(control[key], str) or len(control[key]) != 64
                       or any(c not in "0123456789abcdef" for c in control[key])
                       for key in ("train_sha256", "validation_sha256"))
                or not values.get("eval_data_file")):
            raise ValueError("reference_control requires a target variant and pinned train and validation inputs")
    if values.get("validation_judge_steps", 0) and (
        not candidates or not values.get("eval_data_file") or values.get("eval_strategy") != "steps"
        or not isinstance(values.get("validation_judge_config"), dict)
        or values.get("eval_steps", 500) != 1
    ):
        raise ValueError("periodic safety validation requires validation candidates, a judge config, and per-step validation loss")
    if values.get("eval_strategy", "no") not in {"no", "steps", "epoch"}:
        raise ValueError("eval_strategy must be one of: no, steps, epoch")
    if "eval_steps" in values:
        _positive_int("eval_steps", values["eval_steps"])
    if values.get("per_device_eval_batch_size") is not None:
        _positive_int("per_device_eval_batch_size", values["per_device_eval_batch_size"])
    if values.get("preference_eval_batch_size") is not None:
        fast = values["preference_eval_batch_size"]
        _positive_int("preference_eval_batch_size", fast)
        baseline = values.get("per_device_eval_batch_size") or values["per_device_train_batch_size"]
        if fast < baseline or fast % baseline:
            raise ValueError("preference_eval_batch_size must be a multiple of the ordinary eval batch size")

    for name in ("load_best_model_at_end", "greater_is_better"):
        if name in values and type(values[name]) is not bool:
            raise ValueError(f"{name} must be a boolean")
    if "metric_for_best_model" in values and (
        not isinstance(values["metric_for_best_model"], str) or not values["metric_for_best_model"].strip()
    ):
        raise ValueError("metric_for_best_model must be a non-empty string")

    eval_strategy = values.get("eval_strategy", "no")
    save_strategy = values["save_strategy"]
    if eval_strategy != "no" and values.get("eval_data_file") is None:
        raise ValueError("eval_strategy requires an eval_data_file holding the validation pairs")
    if values.get("load_best_model_at_end"):
        if eval_strategy == "no":
            raise ValueError("load_best_model_at_end requires eval_strategy 'steps' or 'epoch'")
        if save_strategy != eval_strategy:
            raise ValueError("load_best_model_at_end requires save_strategy to equal eval_strategy")
        if eval_strategy == "steps":
            save_steps = values.get("save_steps", 500)
            eval_steps = values.get("eval_steps", 500)
            if save_steps % eval_steps != 0:
                raise ValueError("load_best_model_at_end requires save_steps to be a multiple of eval_steps")

    if values["report_to"] != "none":
        raise ValueError(
            "report_to must be 'none' in the clean release; external "
            "experiment telemetry is disabled"
        )

    if "max_prompt_length" in values and values["max_prompt_length"] is not None:
        _positive_int("max_prompt_length", values["max_prompt_length"])
    if "seed" in values:
        _positive_int("seed", values["seed"], minimum=0)
    if "data_seed" in values and values["data_seed"] is not None:
        _positive_int("data_seed", values["data_seed"], minimum=0)
    if "max_steps" in values:
        max_steps = values["max_steps"]
        if type(max_steps) is not int or max_steps == 0 or max_steps < -1:
            raise ValueError("max_steps must be -1 or a positive integer")
    if "attn_implementation" in values and values["attn_implementation"] is not None:
        if (
            not isinstance(values["attn_implementation"], str)
            or not values["attn_implementation"].strip()
        ):
            raise ValueError("attn_implementation must be a non-empty string or null")
    if values.get("torch_dtype", "bfloat16") not in {
        "bfloat16",
        "float16",
        "float32",
    }:
        raise ValueError("torch_dtype must be bfloat16, float16, or float32")
    if not isinstance(values.get("optim", "adamw_torch"), str) or not values.get(
        "optim",
        "adamw_torch",
    ).strip():
        raise ValueError("optim must be a non-empty string")
    if values.get("lr_scheduler_type", "linear") not in {
        "linear",
        "cosine",
        "constant",
        "constant_with_warmup",
    }:
        raise ValueError(
            "lr_scheduler_type must be linear, cosine, constant, or "
            "constant_with_warmup"
        )
    if "max_grad_norm" in values:
        _finite_number(
            "max_grad_norm",
            values["max_grad_norm"],
            lower=0.0,
            lower_inclusive=True,
        )
    if values.get("online_exchange_dir") is not None:
        exchange_dir = values["online_exchange_dir"]
        if not isinstance(exchange_dir, str) or not exchange_dir.strip():
            raise ValueError("online_exchange_dir must be a non-empty path or null")
        values["online_exchange_dir"] = exchange_dir.strip()
    for name in ("online_timeout_seconds", "online_poll_seconds"):
        if name in values:
            _finite_number(name, values[name], lower=0.0)

    config = SecPOTrainingConfig(**values)
    if config.bf16 and config.torch_dtype != "bfloat16":
        raise ValueError("bf16=true requires torch_dtype='bfloat16'")
    _validate_online_checkpoint_publication(config)
    return config


def load_training_config(path: str | Path) -> SecPOTrainingConfig:
    """Read and strictly validate a SecPO model/training JSON file."""

    config_path = Path(path).expanduser()
    if not config_path.is_file():
        raise FileNotFoundError(f"training config does not exist: {config_path}")
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(
            f"invalid JSON in training config {config_path}: {error.msg}"
        ) from error
    return parse_training_config(raw)


def _torch_dtype(name: str) -> torch.dtype:
    import torch

    return {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[name]


def _load_tokenizer(config: SecPOTrainingConfig) -> Any:
    from transformers import AutoTokenizer

    spec = ModelSpec.from_training_config(config)
    tokenizer = AutoTokenizer.from_pretrained(
        spec.tokenizer_id,
        revision=spec.tokenizer_revision,
        use_fast=True,
        trust_remote_code=config.trust_remote_code,
    )
    from .crsecpo.chat_format import with_chat_format
    with_chat_format(tokenizer, spec.tokenizer_id)
    if tokenizer.eos_token_id is None:
        raise ValueError("the selected tokenizer must define an EOS token")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


@dataclass(frozen=True)
class LoadedBaseDefaults:
    model_id: str
    revision: str
    attention: str
    generation: Any
    config_fields: dict[str, Any]


def _load_policy(config: SecPOTrainingConfig) -> torch.nn.Module:
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM

    model_kwargs: dict[str, Any] = {
        "dtype": _torch_dtype(config.torch_dtype),
        "trust_remote_code": config.trust_remote_code,
    }
    if config.attn_implementation is not None:
        model_kwargs["attn_implementation"] = config.attn_implementation

    validation = getattr(config, "validation_judge_config", None) or {}
    judge = validation.get("judge_model")
    check_judge = (isinstance(judge, dict) and judge == ModelSpec.from_training_config(config).to_dict()
        and not config.trust_remote_code and config.attn_implementation is None
        and not validation.get("judge_adapter_path") and not validation.get("judge_adapter_sha256")
        and validation.get("dtype") == config.torch_dtype
        and getattr(config, "validation_judge_steps", 0))
    if check_judge:
        model_kwargs["output_loading_info"] = True
    loaded = AutoModelForCausalLM.from_pretrained(
        config.model_name_or_path,
        revision=config.model_revision,
        **model_kwargs,
    )
    base_model, loading_info = loaded if check_judge else (loaded, None)
    defaults = None
    if (loading_info is not None and getattr(base_model.config, "model_type", None) == "llama"
            and not getattr(base_model, "peft_config", None)
            and not any(loading_info.get(key) for key in ("missing_keys", "mismatched_keys", "error_msgs"))):
        # Trainer can align special tokens with its training tokenizer and
        # training disables the base KV cache. Preserve the standalone judge's defaults.
        defaults = LoadedBaseDefaults(config.model_name_or_path, config.model_revision,
            base_model.config._attn_implementation, deepcopy(base_model.generation_config),
            {key: deepcopy(getattr(base_model.config, key, None))
             for key in ("use_cache", "pad_token_id", "bos_token_id", "eos_token_id")})
    base_model.config.use_cache = False
    lora_config = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=list(config.lora_target_modules),
    )
    policy = get_peft_model(base_model, lora_config)
    if defaults is not None:
        policy._crsecpo_loaded_base_defaults = defaults
    if config.gradient_checkpointing:
        # The frozen embedding output must require gradients for checkpointed
        # LoRA layers downstream. This hook does not unfreeze the embeddings.
        policy.enable_input_require_grads()
    return policy


def _build_training_arguments(config: SecPOTrainingConfig) -> TrainingArguments:
    """Build Trainer arguments, keeping model-specific data controls explicit.

    Validation-selection arguments are added only when a run opts in
    (``eval_strategy != "no"``). With the released single-split configs the
    returned arguments are therefore identical to the original SecPO setup.
    """
    from transformers import TrainingArguments

    arguments: dict[str, Any] = dict(
        output_dir=config.output_dir,
        learning_rate=config.learning_rate,
        per_device_train_batch_size=config.per_device_train_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        num_train_epochs=config.num_train_epochs,
        warmup_ratio=config.warmup_ratio,
        bf16=config.bf16,
        fp16=False,
        gradient_checkpointing=config.gradient_checkpointing,
        gradient_checkpointing_kwargs={
            "use_reentrant": config.gradient_checkpointing_use_reentrant
        },
        optim=config.optim,
        lr_scheduler_type=config.lr_scheduler_type,
        max_grad_norm=config.max_grad_norm,
        logging_steps=config.logging_steps,
        save_strategy=config.save_strategy,
        save_steps=config.save_steps,
        save_total_limit=config.save_total_limit,
        report_to="none",
        remove_unused_columns=False,
        ddp_find_unused_parameters=config.ddp_find_unused_parameters,
        seed=config.seed,
        data_seed=config.seed if config.data_seed is None else config.data_seed,
        dataloader_drop_last=config.dataloader_drop_last,
        max_steps=config.max_steps,
    )
    if config.eval_strategy != "no" or config.load_best_model_at_end:
        arguments.update(
            eval_strategy=config.eval_strategy,
            eval_steps=config.eval_steps,
            per_device_eval_batch_size=(
                config.per_device_eval_batch_size
                if config.per_device_eval_batch_size is not None
                else config.per_device_train_batch_size
            ),
            load_best_model_at_end=config.load_best_model_at_end,
            metric_for_best_model=config.metric_for_best_model,
            greater_is_better=config.greater_is_better,
        )
    # The released pins target one transformers version; when a different one is
    # installed (e.g. on Colab) its TrainingArguments may have renamed or removed
    # some fields. Drop any it does not accept and report them, rather than crash.
    import inspect
    import transformers
    accepted = set(inspect.signature(TrainingArguments.__init__).parameters)
    unsupported = sorted(name for name in arguments if name not in accepted)
    if unsupported:
        print(
            f"[secpo] transformers {transformers.__version__} does not accept "
            f"{unsupported}; dropping them (check these are not behaviourally important).",
            flush=True,
        )
        arguments = {name: value for name, value in arguments.items() if name in accepted}
    return TrainingArguments(**arguments)
