"""Reuse a newly serialized terminal LoRA adapter within one sweep Trainer."""
from __future__ import annotations

from copy import copy, deepcopy
import errno
import os
from pathlib import Path
import stat
import tempfile

from .sweep_storage import _clone_file

_WEIGHTS = "adapter_model.safetensors"


def _supported(trainer):
    from peft import LoraConfig, PeftModel, PeftModelForCausalLM

    model = trainer.model
    return (type(model) is PeftModelForCausalLM and model is trainer.model_wrapped
            and getattr(model.save_pretrained, "__func__", None) is PeftModel.save_pretrained
            and list(model.peft_config) == ["default"] and type(model.peft_config["default"]) is LoraConfig
            and model.peft_config["default"].task_type == "CAUSAL_LM"
            and not trainer.args.load_best_model_at_end and not trainer.args.push_to_hub
            and trainer.accelerator.distributed_type == "NO" and trainer.args.should_save)


def _matches_live_weights(model, path):
    import numpy as np
    from peft import get_peft_model_state_dict
    from safetensors import safe_open
    import torch

    tensors = get_peft_model_state_dict(model)
    with safe_open(path, framework="pt", device="cpu") as saved:
        if saved.metadata() != {"format": "pt"} or set(saved.keys()) != tensors.keys():
            return False
        for name, live in tensors.items():
            value = saved.get_tensor(name)
            if value.shape != live.shape or value.dtype != live.dtype:
                return False
            # Compare raw bits, including NaN payloads and signed zero. Transfer
            # only one tensor to the CPU at a time for GPU training.
            left = value.reshape(-1).view(torch.uint8).numpy()
            right = live.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
            if not np.array_equal(left, right):
                return False
    return True


def _file_identity(path):
    info = path.lstat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


class TerminalAdapter:
    def __init__(self, scratch, model, config_bytes):
        self.scratch = scratch
        self.weights = Path(scratch.name) / _WEIGHTS
        self.identity = _file_identity(self.weights)
        self.model = model
        self.config = deepcopy(model.peft_config["default"].to_dict())
        self.config_bytes = config_bytes

    @staticmethod
    def save_checkpoint(trainer, output_dir, save):
        """Let Trainer write a fresh checkpoint and retain a private independent weight file."""
        root = os.environ.get("CRSECPO_SWEEP_SCRATCH")
        target = Path(output_dir or trainer.args.output_dir)
        step = trainer.state.global_step
        if (not root or not step or step != trainer.state.max_steps or os.path.lexists(target)
                or target != Path(trainer.args.output_dir) / f"checkpoint-{step}" or not _supported(trainer)):
            save(output_dir, _internal_call=True)
            return None
        try:
            info = Path(root).lstat()
            if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077
                    or Path(root).resolve().is_relative_to(target.parent.resolve())
                    or info.st_dev != target.parent.stat().st_dev):
                raise OSError("private same-filesystem sweep directory unavailable")
            scratch = tempfile.TemporaryDirectory(dir=root)
        except OSError:
            save(output_dir, _internal_call=True)
            return None
        try:
            stage = Path(scratch.name) / "checkpoint"
            save(str(stage), _internal_call=True)
            original = Path(scratch.name) / _WEIGHTS
            try:
                # Keep the original's warm pages for the final comparison.
                # The published checkpoint has its own writable inode.
                clone = Path(scratch.name) / "clone"
                _clone_file(stage / _WEIGHTS, clone)
            except OSError:
                candidate = None
            else:
                (stage / _WEIGHTS).rename(original)
                clone.rename(stage / _WEIGHTS)
                candidate = TerminalAdapter(scratch, trainer.model, (stage / "adapter_config.json").read_bytes())
            try:
                stage.rename(target)
            except OSError as error:
                # Distinct mount points can report the same device number.
                if error.errno != errno.EXDEV:
                    raise
                save(output_dir, _internal_call=True)
                candidate = None
            if candidate is None:
                scratch.cleanup()
            return candidate
        except BaseException:
            scratch.cleanup()
            raise

    def save_final(self, trainer, output_dir, trainer_class):
        """Use Trainer's normal final save for the tokenizer, live args and hooks."""
        model = trainer.model
        from safetensors import SafetensorError

        valid = (model is self.model and _supported(trainer)
                 and self.config == model.peft_config["default"].to_dict())
        if valid:
            try:
                valid = (self.identity == _file_identity(self.weights)
                         and _matches_live_weights(model, self.weights)
                         and self.identity == _file_identity(self.weights))
            except (OSError, SafetensorError):
                valid = False
        if not valid:
            return super(trainer_class, trainer).save_model(output_dir)

        def save_pretrained(directory, **kwargs):
            if kwargs != {"state_dict": None}:
                return model.save_pretrained(directory, **kwargs)
            # PEFT maintains the current model card even with no selected adapters.
            model.save_pretrained(directory, selected_adapters=[])
            (Path(directory) / "adapter_config.json").write_bytes(self.config_bytes)
            try:
                os.replace(self.weights, Path(directory) / _WEIGHTS)
            except OSError as error:
                if error.errno != errno.EXDEV:
                    raise
                model.save_pretrained(directory, **kwargs)

        # Keep the live model and Trainer untouched, including background validation users.
        export = copy(trainer)
        export.model = copy(model)
        export.model.save_pretrained = save_pretrained
        return super(trainer_class, export).save_model(output_dir)
