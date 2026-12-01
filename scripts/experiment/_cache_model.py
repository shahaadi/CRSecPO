"""Cache the selected model and tokenizer before restarting the Colab runtime."""

import os
from pathlib import Path
import stat


DEFAULT_SNAPSHOT = ("meta-llama/Llama-3.1-8B-Instruct", "0e9e39f249a16976918f6564b8830bc894c89659")
DEFAULT_FILES = [
    *(f"model-{i:05}-of-00004.safetensors" for i in range(1, 5)),
    "config.json", "generation_config.json", "model.safetensors.index.json",
    "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json",
]


def missing_files(snapshot):
    missing = []
    for name in DEFAULT_FILES:
        try:
            info = (Path(snapshot) / name).stat()
        except FileNotFoundError:
            missing.append(name)
        else:
            if not stat.S_ISREG(info.st_mode) or info.st_size == 0:
                missing.append(name)
    return missing


def cache_model(repository, revision):
    from huggingface_hub import snapshot_download

    if (repository, revision) != DEFAULT_SNAPSHOT:
        return snapshot_download(repository, revision=revision)
    try:
        snapshot = snapshot_download(repository, revision=revision, local_files_only=True)
    except FileNotFoundError:
        missing = DEFAULT_FILES
    else:
        missing = missing_files(snapshot)
        if not missing:
            return snapshot
    snapshot = snapshot_download(repository, revision=revision, allow_patterns=missing)
    if remaining := missing_files(snapshot):
        raise ValueError("Pinned model snapshot is missing required files: " + ", ".join(remaining))
    return snapshot


if __name__ == "__main__":
    model_id, revision = os.environ["MODEL_ID"], os.environ["MODEL_REVISION"]
    print(f"Caching {model_id}@{revision} for offline inference...")
    print("cached at:", cache_model(model_id, revision))
    tokenizer_id, tokenizer_revision = os.environ["TOKENIZER_ID"], os.environ["TOKENIZER_REVISION"]
    if (tokenizer_id, tokenizer_revision) != (model_id, revision):
        from transformers import AutoTokenizer

        print(f"Caching tokenizer files for {tokenizer_id}@{tokenizer_revision}...")
        AutoTokenizer.from_pretrained(tokenizer_id, revision=tokenizer_revision, trust_remote_code=False)
