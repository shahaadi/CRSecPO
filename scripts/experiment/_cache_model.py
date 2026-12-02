"""Cache the selected model and tokenizer before restarting the Colab runtime."""

import json
import os
from pathlib import Path
import stat


DEFAULT_SNAPSHOT = ("meta-llama/Llama-3.1-8B-Instruct", "0e9e39f249a16976918f6564b8830bc894c89659")
DEFAULT_FILES = [
    *(f"model-{i:05}-of-00004.safetensors" for i in range(1, 5)),
    "config.json", "generation_config.json", "model.safetensors.index.json",
    "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json",
]


def snapshot_issues(snapshot):
    from safetensors import SafetensorError, safe_open

    missing = []
    damaged = []
    for name in DEFAULT_FILES:
        path = Path(snapshot) / name
        try:
            info = path.stat()
            if not stat.S_ISREG(info.st_mode) or info.st_size == 0:
                damaged.append(name)
            elif name.endswith(".safetensors"):
                # The header validates the tensor offsets against the file length
                # without loading the tensor data or hashing all four shards.
                with safe_open(path, framework="np") as shard:
                    if not shard.keys():
                        damaged.append(name)
            else:
                with path.open(encoding="utf-8") as metadata:
                    if not isinstance(json.load(metadata), dict):
                        damaged.append(name)
        except FileNotFoundError:
            missing.append(name)
        except (SafetensorError, UnicodeDecodeError, json.JSONDecodeError):
            damaged.append(name)
    return missing, damaged


def download_model(repository, revision):
    from huggingface_hub import snapshot_download

    if (repository, revision) != DEFAULT_SNAPSHOT:
        return snapshot_download(repository, revision=revision)
    try:
        # Locate the cached directory, including partial snapshots. Recent Hub
        # clients otherwise require every remote file, including the original weights.
        snapshot = snapshot_download(repository, revision=revision, local_files_only=True, allow_patterns=[])
    except FileNotFoundError:
        missing, damaged = DEFAULT_FILES, []
    else:
        missing, damaged = snapshot_issues(snapshot)
        if not missing and not damaged:
            return snapshot
    if missing:
        snapshot = snapshot_download(repository, revision=revision, allow_patterns=missing)
    if damaged:
        # A normal download reuses an existing damaged blob at the pinned revision.
        snapshot = snapshot_download(repository, revision=revision, allow_patterns=damaged, force_download=True)
    missing, damaged = snapshot_issues(snapshot)
    if missing or damaged:
        raise ValueError("Incomplete pinned model snapshot: " + ", ".join(missing + damaged))
    return snapshot


def cache_model(repository, revision, tokenizer_id=None, tokenizer_revision=None):
    from secpo.crsecpo.inference import ModelSpec, load_pinned_tokenizer, validate_local_model_spec

    spec = ModelSpec(repository, revision, tokenizer_id or repository, tokenizer_revision or revision)
    validate_local_model_spec(spec)
    local_model = Path(spec.model_id)
    snapshot = str(local_model.resolve()) if local_model.is_dir() else download_model(repository, revision)
    if Path(spec.tokenizer_id).is_dir():
        load_pinned_tokenizer(spec)
    elif (spec.tokenizer_id, spec.tokenizer_revision) != (repository, revision):
        from transformers import AutoTokenizer

        print(f"Caching tokenizer files for {spec.tokenizer_id}@{spec.tokenizer_revision}...")
        AutoTokenizer.from_pretrained(spec.tokenizer_id, revision=spec.tokenizer_revision, trust_remote_code=False)
    return snapshot


if __name__ == "__main__":
    model_id, revision = os.environ["MODEL_ID"], os.environ["MODEL_REVISION"]
    from secpo.crsecpo.progress import watch

    print(f"Caching {model_id}@{revision} for offline inference...", flush=True)
    with watch("caching pinned model and tokenizer", persist=False):
        print("cached at:", cache_model(model_id, revision, os.environ["TOKENIZER_ID"], os.environ["TOKENIZER_REVISION"]))
