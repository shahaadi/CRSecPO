"""Check the saved structure of single-process Trainer/PEFT checkpoints without loading weights."""
import json
from pathlib import Path
import zipfile


def _torch_archive(path):
    # The supported Trainer writes torch.save ZIP archives. Reading the central
    # directory catches interrupted writes without reading or unpickling tensors.
    with zipfile.ZipFile(path) as archive:
        members = {Path(item.filename).name for item in archive.infolist()}
        if not {"data.pkl", "version"} <= members:
            raise ValueError(f"incomplete PyTorch archive: {path.name}")


def _validate_adapter_header(tensors, config):
    keys = tensors.keys()
    if not keys:
        raise ValueError("empty adapter")
    # The fixed trainer uses ordinary PEFT LoRA. Both factors must have
    # survived the save even if the safetensors header itself is valid.
    if config.get("peft_type") != "LORA" or not config.get("target_modules") or config.get("use_bdlora"):
        return
    count = 0
    for left, right in ((".lora_A.weight", ".lora_B.weight"), (".lora_embedding_A", ".lora_embedding_B")):
        a = {key.removesuffix(left) for key in keys if key.endswith(left)}
        b = {key.removesuffix(right) for key in keys if key.endswith(right)}
        if a != b:
            raise ValueError("incomplete LoRA A/B weight pair")
        for prefix in a:
            shape_a = tensors.get_slice(prefix + left).get_shape()
            shape_b = tensors.get_slice(prefix + right).get_shape()
            if (len(shape_a) < 2 or len(shape_b) < 2 or shape_a[0] <= 0
                    or (len(shape_a) == len(shape_b) == 2 and shape_a[0] != shape_b[1])):
                raise ValueError("incompatible LoRA A/B weight shapes")
        count += len(a)
    if not count:
        raise ValueError("missing LoRA adapter weights")


def checkpoint_state(directory, *, resume=True):
    directory = Path(directory)
    try:
        state = json.loads((directory / "trainer_state.json").read_text())
        step, limit = state["global_step"], state["max_steps"]
        if type(step) is not int or type(limit) is not int or not 0 < step <= limit:
            raise ValueError("invalid completed step count")
        suffix = directory.name.removeprefix("checkpoint-")
        if (resume and suffix != directory.name and suffix.isascii() and suffix.isdigit()
                and int(suffix) != step):
            raise ValueError("checkpoint number differs from Trainer global_step")
        config = json.loads((directory / "adapter_config.json").read_text())
        if not isinstance(config.get("peft_type"), str) or not config["peft_type"]:
            raise ValueError("missing adapter type")
        weights = directory / "adapter_model.safetensors"
        if weights.exists():
            from safetensors import SafetensorError, safe_open
            try:
                with safe_open(weights, framework="numpy") as tensors:
                    _validate_adapter_header(tensors, config)
            except SafetensorError as exc:
                raise ValueError("incomplete safetensors adapter") from exc
        else:
            _torch_archive(directory / "adapter_model.bin")
        if resume:
            for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth"):
                _torch_archive(directory / name)
    except (AttributeError, KeyError, OSError, TypeError, ValueError, zipfile.BadZipFile) as exc:
        raise ValueError(f"Expected complete single-process Trainer/PEFT checkpoint; "
                         f"missing or empty artifacts, or invalid contents in {directory}: {exc}") from exc
    return state
