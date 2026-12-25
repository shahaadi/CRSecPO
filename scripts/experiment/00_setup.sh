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
editable_args=(-q -e "${REPO_ROOT}" --no-deps)
if python - <<'PYTHON'
import sys
import tomllib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

try:
    import setuptools.build_meta  # Make the backend's bundled wheel visible, if present.
    from packaging.requirements import Requirement

    for value in tomllib.loads(Path("pyproject.toml").read_text())["build-system"]["requires"]:
        requirement = Requirement(value)
        if requirement.marker is None or requirement.marker.evaluate():
            if not requirement.specifier.contains(version(requirement.name), prereleases=True):
                sys.exit(1)
except (ImportError, PackageNotFoundError):
    sys.exit(1)
PYTHON
then
  editable_args+=(--no-build-isolation)
fi
echo "Installing the local experiment package."
python -m secpo.crsecpo.progress "installing the experiment package" python -m pip install "${editable_args[@]}"
runtime_deps=("transformers>=5.5" "peft>=0.19" "datasets>=4" "accelerate>=1.1" "safetensors>=0.7" "openai>=1.45.0")
if [ "${PAIRS_BACKEND}" = "vllm" ] || [ "${EVAL_BACKEND:-hf}" = "vllm" ]; then
  runtime_deps+=(vllm)
fi
# A resumed study must keep its original engine; run_pku_study.sh prints these pins.
read -r -a pins <<< "${CRSECPO_RUNTIME_PINS:-}"
runtime_deps+=(${pins[@]+"${pins[@]}"})
# Resolve vLLM and Transformers together so a later pip invocation cannot
# silently replace the version chosen for training.
echo "Resolving and installing the training and inference dependencies."
python -m secpo.crsecpo.progress "installing training and inference dependencies" python -m pip install -q "${runtime_deps[@]}"
python -m pip uninstall -q -y torchao 2>/dev/null || true

# The Hub client reads HF_TOKEN from the environment (or an existing login).
python "${REPO_ROOT}/scripts/experiment/_cache_model.py"

echo "Setup complete. Restart the Colab session before running the sweep."
