#!/usr/bin/env bash
# Stage 0: install deps, authenticate to the Hugging Face hub, and pre-download
# the pinned Llama snapshot. Pair generation loads the model with
# local_files_only, so the weights MUST be cached before stage 1.
set -euo pipefail
CRSECPO_SETUP_ONLY=1 source "$(dirname "${BASH_SOURCE[0]}")/config.sh"

echo "== Stage 0: setup =="

# Colab already ships a CUDA-matched torch; downgrading it to the repo's exact
# pins breaks the GPU build (and the latest vLLM needs the newer torch). So
# install the secpo CODE without forcing its pinned deps, then add its runtime
# libraries loosely so they match the torch already on the machine.
python -m pip install -q --upgrade pip
python -m pip install -q -e "${REPO_ROOT}" --no-deps
runtime_deps=("transformers>=5.5" "peft>=0.19" "datasets>=4" "accelerate>=1.1" "safetensors>=0.7" "openai>=1.40")
if [ "${PAIRS_BACKEND}" = "vllm" ] || [ "${EVAL_BACKEND:-hf}" = "vllm" ]; then
  runtime_deps+=(vllm)
fi
# Resolve vLLM and Transformers together so a later pip invocation cannot
# silently replace the version chosen for training.
python -m pip install -q "${runtime_deps[@]}"
python -m pip uninstall -q -y torchao 2>/dev/null || true

# The Hub client reads HF_TOKEN from the environment (or an existing login).
python - <<'PYTHON'
import os
from huggingface_hub import snapshot_download

model_id, revision = os.environ["MODEL_ID"], os.environ["MODEL_REVISION"]
print(f"Downloading {model_id}@{revision} into the Hugging Face cache...")
# The pinned Llama repository also distributes weights for Meta's original
# runtime. HF, PEFT and vLLM here all load the Transformers-format weights.
options = {"ignore_patterns": ["original/*"]} if (
    model_id == "meta-llama/Llama-3.1-8B-Instruct" and
    revision == "0e9e39f249a16976918f6564b8830bc894c89659") else {}
print("cached at:", snapshot_download(model_id, revision=revision, **options))
tokenizer_id, tokenizer_revision = os.environ["TOKENIZER_ID"], os.environ["TOKENIZER_REVISION"]
if (tokenizer_id, tokenizer_revision) != (model_id, revision):
    from transformers import AutoTokenizer
    print(f"Caching tokenizer files for {tokenizer_id}@{tokenizer_revision}...")
    AutoTokenizer.from_pretrained(tokenizer_id, revision=tokenizer_revision, trust_remote_code=False)
PYTHON

echo "Setup complete. Restart the Colab session before running the sweep."
