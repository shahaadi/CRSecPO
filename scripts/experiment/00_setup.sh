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
python -m pip install -q "transformers>=5.5" "peft>=0.19" "datasets>=4" "accelerate>=1.1" "safetensors>=0.7"
python -m pip install -q "openai>=1.40"   # optional OpenAI grading judge for stage 4
# PEFT eagerly version-checks torchao during LoRA injection and errors on the old
# torchao Colab preinstalls. We never use torchao (plain bf16 LoRA), so remove it.
python -m pip uninstall -q -y torchao 2>/dev/null || true
if [ "${PAIRS_BACKEND}" = "vllm" ] || [ "${EVAL_BACKEND:-hf}" = "vllm" ]; then
  python -m pip install -q "vllm" || { echo "vLLM install failed; set PAIRS_BACKEND=hf and EVAL_BACKEND=hf before both setup and the sweep"; exit 1; }
fi

# The Hub client reads HF_TOKEN from the environment (or an existing login).
python - <<'PYTHON'
import os
from huggingface_hub import snapshot_download

for model_id, revision in dict.fromkeys((
    (os.environ["MODEL_ID"], os.environ["MODEL_REVISION"]),
    (os.environ["TOKENIZER_ID"], os.environ["TOKENIZER_REVISION"]),
)):
    print(f"Downloading {model_id}@{revision} into the Hugging Face cache...")
    print("cached at:", snapshot_download(model_id, revision=revision))
PYTHON

echo "Setup complete. Restart the Colab session before running the sweep."
