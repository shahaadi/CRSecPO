"""Recover the decoding and grading settings of a published Stage 4 evaluation."""
import json
from pathlib import Path

from .evaluation import _hash, _judge_template_sha256, _verify_protocol, recorded_generation_engine
from .inference import GenerationConfig
from .json_io import sha256
from .openai_judge import DEFAULT_MAX_COMPLETION_TOKENS
from .prompts import RUBRIC


def read_applied_evaluation(path, directory, label, seed):
    """Check the applied settings against the protocol without loading model weights."""
    path = Path(path)
    config = json.loads(path.read_bytes())
    protocol = _verify_protocol(directory)
    if protocol.get("split", "test") != "test" or set(protocol["checkpoints"]) != {label}:
        raise ValueError(f"Expected a held-out {label} evaluation in {directory}")
    policy = protocol["checkpoints"][label]
    identity = policy.get("backend_identity") or {}
    engine = config.get("generation_backend", "hf")
    if (config["seed"] != seed or protocol["seed"] != seed or config["model"] != policy["model"]
            or engine != identity.get("engine", "hf")
            or config["judge_model"] != protocol["judge"]["model"]
            or GenerationConfig(**config.get("generation", {})).to_dict() != protocol["generation_config"]
            or GenerationConfig(**config.get("judge_generation", {"temperature": 0})).to_dict() != protocol["judge_config"]
            or _hash(config.get("rubric", RUBRIC)) != protocol["rubric_sha256"]
            or _judge_template_sha256() != protocol["judge_template_sha256"]
            or ("judge_max_completion_tokens" in protocol and protocol["judge_max_completion_tokens"]
                != config.get("judge_max_completion_tokens", DEFAULT_MAX_COMPLETION_TOKENS))):
        raise ValueError(f"Held-out evaluation config {path} does not match its published protocol")
    if engine == "vllm" and (config.get("vllm_dtype", "bfloat16") != identity["dtype"]
                             or int(config.get("vllm_max_model_len", 8192)) != identity["max_model_len"]):
        raise ValueError(f"Held-out vLLM dtype or context length in {path} differs from the published protocol")
    return config, protocol


def heldout_config_for_arm(arm, seed):
    """Locate an original or shared-pair control arm's exact held-out settings."""
    arm = Path(arm)
    run = arm.parent.parent
    slot = arm.name
    label = "crsecpo" if slot in {"v0", "v1", "v2", "v3", "v4", "g1", "g3"} else slot
    config, protocol = read_applied_evaluation(run / "configs" / f"eval_{slot}.applied.json",
                                               run / "eval" / slot, label, seed)
    identity = protocol["checkpoints"][label].get("backend_identity") or {}
    adapter_sha = identity.get("adapter", identity).get("adapter_sha256")
    if not adapter_sha or config.get("adapter_sha256") not in (None, adapter_sha):
        raise ValueError(f"Held-out adapter digest is missing or differs from the applied configuration: {arm}")
    # The applied filesystem path may have belonged to a previous Colab VM.
    # Bind to the recorded content in this arm, including any archived training evidence.
    for member, field in (("training_manifest.json", "training_manifest_sha256"),
                          ("trainer_state.json", "trainer_state_sha256")):
        if field in identity and sha256(arm / member) != identity[field]:
            raise ValueError(f"Held-out {member} digest differs from the saved arm: {arm}")
    config.update(adapter_sha256=adapter_sha, generation=protocol["generation_config"],
                  judge_generation=protocol["judge_config"])
    if config.get("generation_backend") == "vllm":
        # A checkpoint has its own LoRA digest and training evidence. Only the
        # underlying engine/sampler identity must equal the final evaluation's.
        config["heldout_vllm_identity"] = recorded_generation_engine(identity)
    return config
