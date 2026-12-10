#!/usr/bin/env bash
set -euo pipefail
repo=/content/CRSecPO
assets=/content/utility-assets
revision=153e900990ac30ec90e98f725494ed74701a8263
google=bb18d9b0cb460fee1a080fa2eeb4109fe3805275
gsm=3101c7d5072418e28b9008a6636bde82a006892c
mkdir -p "$assets/archived"
if ! git -C "$repo" cat-file -e "$revision^{commit}" 2>/dev/null; then
  git -C "$repo" fetch --depth=1 origin "$revision"
fi
git -C "$repo" archive "$revision" src configs | tar -x -C "$assets/archived"
if [[ ! -d "$assets/google-research/.git" ]]; then git init -q "$assets/google-research"; fi
git -C "$assets/google-research" sparse-checkout set instruction_following_eval
git -C "$assets/google-research" fetch --depth=1 --filter=blob:none https://github.com/google-research/google-research.git "$google"
git -C "$assets/google-research" checkout --detach FETCH_HEAD
cp "$assets/google-research/instruction_following_eval/data/input_data.jsonl" "$assets/ifeval.jsonl"
curl -fsSL "https://raw.githubusercontent.com/openai/grade-school-math/$gsm/grade_school_math/data/test.jsonl" -o "$assets/gsm8k.jsonl"
curl -fsSL "https://raw.githubusercontent.com/openai/grade-school-math/$gsm/grade_school_math/dataset.py" -o "$assets/dataset.py"
python -m pip install -q -r "$assets/google-research/instruction_following_eval/requirements.txt"
python -m nltk.downloader -q punkt punkt_tab
