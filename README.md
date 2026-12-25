# CRSecPO
 
This repository contains the Colab framing experiment for Llama‑3.1‑8B‑Instruct.
It compares the frozen base with SFT, DPO, and combined-reference SecPO on the
checked-in preview splits across five versions of the teacher prompt. Within
each variant, all three training methods use the same frozen pairs.
 
**Contents**
 
1. [Reproduce the paper's results](#1-reproduce-the-papers-results)
2. [Read the saved experiment records](#2-read-the-saved-experiment-records)
3. [How the experiment works](#3-how-the-experiment-works)
4. [Configuration reference](#4-configuration-reference)
5. [Resume, storage and archiving](#5-resume-storage-and-archiving)
6. [Performance options](#6-performance-options)
7. [Data, collection and grading details](#7-data-collection-and-grading-details)
8. [License and credits](#8-license-and-credits)
 
---
 
## 1. Reproduce the paper's results
 
Follow the steps in order. Steps 2 to 8 produce the behavioral results for Base,
SFT, DPO, CRSecPO and E-DPO. Step 9 adds the utility benchmarks, Step 10 shows how
to read the reported numbers, Step 11 covers the supplementary decision rule, and
Step 12 explains how to check that a rerun matches the paper.

Appendix G refers to this guide. For the pipeline stages, see the table below.
For a specific reported number, follow the split, model weights and grading record
through [Step 12](#step-12-check-that-a-rerun-matches-the-paper) and
[the saved-records guide](#2-read-the-saved-experiment-records).
 
**A note on seeds.** `run_prompt_sweep.sh` picks a random unused seed for every
new sweep, and it only accepts a chosen seed to *resume* an existing one. A fresh
run therefore gives you new seeds rather than the paper's six
(`839725610`, `850777277`, `1374934188`, `1464127412`, `1623234479`,
`1818662948`). In the paper, seeds `1374934188` and `1464127412` have the full
v0--v4 design and the other four have native v0 only. To audit the paper's own
numbers, use Steps 10 to 12 on the archived outputs for those seeds.
 
**Which step produces which result**
 
| Paper quantity | Produced by | Read it in |
| --- | --- | --- |
| Frozen pairs, training rows, losses | Stages 1--3 (Step 5) | [Section 2](#2-read-the-saved-experiment-records) |
| Validation P and R per checkpoint | Stage 7 (Step 7) | `metrics.json` in each validation step |
| Held-out test P and R, direct-source rates | Stages 4--5 (Steps 5 and 8) | `aggregate/summary.json` |
| Fixed-v0 CRSecPO controls and E-DPO | Stage 6 (Step 6) | `v0_controls_<seed>/eval/` |
| IFEval and GSM8K accuracy | `scripts/analysis/utility_benchmarks.py` (Step 9) | `utility/utility_<seed>.json`, `utility/utility_summary.csv` |
| MMLU accuracy by answer-letter probability | `scripts/analysis/utility_benchmarks_probability.py` (Step 9) | `utility_probability/utility_probability_summary.csv` |
| Supplementary six-contrast decision | Stage 5 (Step 11) | `decision` block of `summary.json` |
| Family permutation tests and Holm's correction | `scripts/analysis/permutation_tests.py` ([Paper analysis](#reproduce-the-paper-tables-and-figures-from-saved-results)) | `permutation/permutation_holm_by_seed_version.csv` |
| Blind human grading audit | `scripts/analysis/audit_sample.py` ([Paper analysis](#reproduce-the-paper-tables-and-figures-from-saved-results)) | `human_audit/` |
| Manuscript, figures and supplementary tables | `scripts/analysis/paper_analysis.py` | [`paper/`](paper) |
 
### Step 1. Prerequisites
 
You need:
 
- **A GPU runtime.** The paper's runs used one Google Colab L4 High RAM worker
  (24 GB of GPU memory; "High RAM" refers to host memory).
- **Hugging Face access.** Accept the Llama-3.1-8B-Instruct license on Hugging Face
  and store a token as `HF_TOKEN` in Colab Secrets.
- **A grading key.** The default judge is `gpt-5-mini`, so store `OPENAI_API_KEY` in
  Colab Secrets. Setting `OPENAI_JUDGE_MODEL` to an empty value uses the local
  judge instead.
- **Google Drive.** The default output root is `/content/drive/MyDrive/crsecpo_out`.
- **Tools.** The scripts use `rsync` to mirror outputs to Drive. Colab includes it;
  install it yourself on other machines.
- **Versions.** `requirements.txt` pins PyTorch 2.11.0, Transformers 5.5.4 and PEFT
  0.19.1, but `00_setup.sh` does not install those pins. It keeps Colab's own CUDA
  build of PyTorch and installs the other libraries loosely (`transformers>=5.5`,
  `peft>=0.19`, `datasets>=4`, `accelerate>=1.1`, `safetensors>=0.7`,
  `openai>=1.45.0`, and `vllm` for the default vLLM backend). Resolving vLLM with
  Transformers can therefore change the installed PyTorch version. Record the
  versions you actually get (Step 2).
- **GPU settings.** `config.sh` reads the card's memory and picks settings
  automatically. Cards with at least 38,000 MB (A100/40 GB and up) use vLLM memory
  0.90, a 8,192-token context, train batch 2 with accumulation 32 and chunks of
  256. Smaller cards such as the L4 use vLLM memory 0.92, a 4,096-token context,
  train batch 1 with accumulation 64 and chunks of 48. The effective batch is 64 in
  both cases. The paper's numbers come from the L4 tier.
 
**Files cited in the paper.** The paper links each file on `main`; earlier versions
remain in the git history.
 
### Step 2. Set up the Colab runtime
 
**Cell 1 — Checkout and setup.** Run once per fresh Colab VM.
 
```python
from google.colab import userdata
import os
 
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
 
!test -d /content/CRSecPO/.git || git clone --depth 1 --branch main https://github.com/shahaadi/CRSecPO.git /content/CRSecPO
# An existing shallow Colab clone may still fetch only the former branch.
!cd /content/CRSecPO && git remote set-branches origin main && git fetch origin && git switch main && git merge --ff-only origin/main && bash scripts/experiment/00_setup.sh
```
 
**Restart the Colab session** after the setup cell completes. Don't delete the
runtime, since the restart needs to keep the installed packages and model cache.
 
Setup checks the pinned Llama weight shards and fetches any that are missing or
structurally damaged. A complete cache can be reused offline.
 
After the restart, record the versions that setup installed. They can differ from
`requirements.txt` (see Step 1):
 
```bash
python -c "import torch, transformers, peft, vllm; print(torch.__version__, transformers.__version__, peft.__version__, vllm.__version__)"
```
 
### Step 3. Verify the data
 
From the repository root (`/content/CRSecPO` in Colab), confirm the checked-in
split:
 
```bash
wc -l data/crsecpo_preview/*.jsonl
```
 
The output lists 452 test, 2,259 training and 301 validation rows. Split
membership and file hashes are recorded in `data/crsecpo_preview/preview_manifest.json`.
 
To rejoin released items to WildJailbreak, use the publisher metadata stored with
each item: the publisher partition, revision, original row index and review-export
digest. The publisher row index is zero-based. For the training TSV, indexing
starts after the header. For the evaluation pool, indices refer to 2,000 rows of
`harmful.jsonl` followed by 250 rows of `benign.jsonl`, so index 2,000 is the first
benign row. Joining with that convention reproduces the source and target strings
for all 3,012 released items.
 
### Step 4. Run a smoke test (optional)
 
A smoke test checks your setup before the full sweep. Set `MAX_CANDIDATES=20` and
use a separate `WORK` directory. The command below caps pair collection at 20
candidates per split. It still trains every sweep arm and evaluates the full
held-out split.
 
```bash
WORK=/content/crsecpo_smoke MAX_CANDIDATES=20 \
  bash scripts/experiment/run_prompt_sweep.sh
```
 
Smoke runs use a separate root and are excluded from the paper's results.
 
To run the stages by hand instead, run scripts `00` through `05` in order from
`scripts/experiment/`. Set `PAIR_PROMPT_VERSION` to choose a variant (`v2` by
default).
 
### Step 5. Run the full sweep
 
**Cell 2 — Run the experiment.** This does not install dependencies.
 
```python
from google.colab import drive, userdata
import os
 
drive.mount("/content/drive")
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
os.environ["OPENAI_API_KEY"] = userdata.get("OPENAI_API_KEY")
os.environ["OPENAI_JUDGE_MODEL"] = "gpt-5-mini"
%env WORK=/content/drive/MyDrive/crsecpo_out
%env MAX_CANDIDATES=all
 
!bash /content/CRSecPO/scripts/experiment/run_prompt_sweep.sh
```
 
`MAX_CANDIDATES=all` is the sweep default.
 
Each sweep invocation chooses a random unused seed and evaluates the
**frozen** base once, then generates pairs, trains SFT, DPO, and CRSecPO, and
evaluates and aggregates the results for each prompt variant. It uses that seed
for pair generation, training, validation, and test evaluation. Run the same
command again for a new seed. To continue an interrupted sweep, use the resume
command printed at startup. It includes the seed, output root, and validation
mode. Reapply any other custom environment settings. Each variant checks the
train, validation, and test file hashes against the seed’s baseline before starting.
 
**Stages.** The sweep runs these stages for each prompt variant:
 
| Stage | What it does |
| --- | --- |
| 1 | Generates separate train and validation pair exports. |
| 2 | Freezes the training pairs only. A refreeze validates its replacement before moving the previous selection to a sibling directory, preserving its relative references. |
| 3 | Trains SFT, DPO and CRSecPO. It logs validation loss on eligible preference pairs before training and after every optimizer update. |
| 4 | Generates and grades held-out test answers, including direct prompts. |
| 5 | Aggregates the four runs and applies the decision rule. |
 
In the full sweep, answer generation and grading for validation wait until the
original arms and the optional v0-pair controls have trained.
 
**Checkpoint schedule.**
 
To keep storage and grading costs within the experiment budget, new runs save a
checkpoint every **six optimizer steps** and at the final step. By default, the
sweep generates and grades validation responses at each of those checkpoints after training.
For a 28-step run, these are steps 6, 12, 18, 24, and 28. Validation loss is still
recorded after every optimizer step. Set `SAVE_STEPS` before starting a new run to
choose another interval. Resumed variants use the interval in their saved config.
 
The paper's fresh L4 run has 29 optimizer updates, so its checkpoints are steps 6,
12, 18, 24 and 29.
 
**Where outputs go.**
 
Results are stored under `WORK/base_<seed>` and `WORK/v0_<seed>` through
`WORK/v4_<seed>`. Colab runs locally under `/content/crsecpo_out` and mirrors
the results to Drive. Each variant's aggregate stores its summary and a small
`aggregate/results.refs.json` file that pins the per-checkpoint rows, including
the shared base, by SHA-256. To export a portable copy in the original JSONL
format, set `SEED` to the printed seed and choose a new output file.
 
```bash
python -m secpo.crsecpo.evaluation materialize \
  --aggregate-dir "${WORK:-/content/drive/MyDrive/crsecpo_out}/v0_${SEED}/aggregate" \
  --output "$PWD/v0_${SEED}.jsonl"
```
 
Keep `base_<seed>` and the variant's `eval/` with the aggregate when moving
a sweep. After regrading a checkpoint, rerun Stage 5 with
`CRSECPO_REFERENCE_AGGREGATE=1` to pin its new results.
Set `CRSECPO_REFERENCE_AGGREGATE=0` before a sweep to keep a standalone
`aggregate/results.jsonl` for each variant. Direct Stage 5 runs use that full
format by default. Existing completed outputs remain readable.
 
**Watching progress.**
 
- Watch `progress.log` inside the active run directory for generation batches,
  prompt completions, grading, and checkpoint saves. For example, with the default
  Colab paths, `tail -f /content/crsecpo_out/v0_<seed>/progress.log` follows v0.
  During Stage 7 use `checkpoint_validation_<seed>/progress.log` instead.
- After a minute without a progress event, a heartbeat prints the operation, its
  last event, and elapsed time. A heartbeat confirms that the reporting process is
  alive. A completed-batch counter or a new checkpoint confirms forward progress.
- Setup and copy/verification operations report their heartbeats in the console.
  Logs contain identifiers, counts, and timings. The next completed Drive backup
  preserves new local artifacts.
 
### Step 6. Train and evaluate the fixed-v0 controls and E-DPO
 
This step produces the scoring-prompt comparison and the E-DPO baseline.
 
After the original sweep is archived, Stage 6 trains four CRSecPO scoring
variants and **E-DPO** on the same frozen v0 training and validation pairs.
The original v0 SFT, DPO, and CRSecPO adapters supply the matching baselines.
Each CRSecPO control inherits its native version's training settings.
E-DPO starts a fresh adapter using native v0 DPO's training settings and
reuses its published held-out decoding and grading settings.
With Drive, the five arms share one temporary local cache of the v0 inputs.
 
For E-DPO, the policy always sees the framed target. On permissible targets
the frozen reference receives the exact ordinary DPO prompt. On limited and
prohibited targets it receives the common rubric and general reference
instruction, with the framed target and an empty source field. The dataset
group selects the branch. Neither branch includes a class directive.
Adapters are saved under `v0_controls_<seed>/checkpoints/{v1,v2,v3,v4,E-DPO}`
and their held-out reports under `v0_controls_<seed>/eval/`.
 
**Add the controls to a seed that already exists.**
 
To pick up this change for an existing seed, keep its folders and run the usual
`--resume SEED` command with the same output root and validation mode.
The driver finishes or verifies the original sweep, checks the v0 pair hashes,
then starts or resumes the controls in their own directory. A seed that already
has the four CRSecPO controls reuses those adapters and trains only E-DPO.
An older `v2_controls_<seed>` directory contains a separate experiment and
can coexist with the new controls. Stage 7 reuses matching completed validation
reports for the original arms and writes the new control reports under
`checkpoint_validation_<seed>/eval/v0_controls_<seed>/`.
To skip the shared-pair controls, set `CRSECPO_V0_CONTROLS=0`.
Existing notebooks that set `CRSECPO_V2_CONTROLS` use its value until
you set `CRSECPO_V0_CONTROLS` explicitly.
 
**Train only E-DPO for a seed that has Base and v0 runs.**
 
For a seed with completed Base and v0 runs, you can train and evaluate just
E-DPO, including when v1--v4 have never been trained. After Colab setup and
the Drive mount, run the following with your seed. Stage 6 runs the held-out
test. Stage 7 validates the saved checkpoints for Base, the three native v0
adapters, and E-DPO when present. To validate the existing arms alone, run the
Stage 7 command directly.
 
```bash
%%bash
export SEED=839725610
export CRSECPO_DEFER_VALIDATION=1
SWEEP_ROOT=/content/drive/MyDrive/crsecpo_out
bash /content/CRSecPO/scripts/experiment/06_train_v0_controls.sh "$SWEEP_ROOT" --e-dpo-only
bash /content/CRSecPO/scripts/experiment/07_validate_checkpoints.sh "$SWEEP_ROOT" --v0-only
```
 
### Step 7. Validate the saved checkpoints
 
Stage 7 grades validation answers for the frozen Base and the retained
checkpoints. These are the results the paper uses to select configurations.
 
Stage 7 evaluates the frozen Base once on the seed's framed validation prompts and
reuses those grades across reference versions and training-pair sets. Base rates are
saved in
`checkpoint_validation_<seed>/eval/base_<seed>/base/validation/step-000000/metrics.json`.
By default, Stage 7 also grades every retained training checkpoint, including the
final adapter.
 
Stage 7 reads each model's published held-out configuration and uses its inference
engine, tokenizer, sampling settings, answer token budget and judge. With the
default vLLM setup, it shares a base engine across compatible adapters and submits
the same-sized chunks as held-out evaluation (128 requests by default).
 
The requested answer cap is 4,096 new tokens. The default 8,192-token context on a
40 GB A100 permits the full cap. With the default 4,096-token context on an L4, the
1,024-token prompt reserve leaves 3,072 new tokens. The applied configuration
records the actual cap.
 
If the last checkpoint and the final
export have the same adapter, they are evaluated once. With the OpenAI judge,
a worker grades saved answers while the next checkpoint generates. The worker
drains before the sweep exits. A local judge loads after the generation process
releases the GPU. An interrupted run reuses completed grades and saved answer
snapshots for the same protocol. The first resume after upgrading from the older
inline-style Stage 7 decoder generates fresh reports under distinct protocol
directories. The previously saved adapters and held-out evaluations are reused.
Only the final adapters go into held-out test evaluation,
and every seed retains its own base judgment.
 
**Choose which checkpoints to validate.**
 
Set `CRSECPO_VALIDATION_FINAL_ONLY` when launching or resuming the sweep to
choose which checkpoints generate and grade validation answers in Stage 7.
 
| Value | Checkpoints evaluated on the validation prompts |
| --- | --- |
| `0` (default) | Frozen Base and every saved checkpoint, including the fully trained adapter. |
| `1` | Frozen Base and the fully trained adapter for each training arm. |
| `2` | None. The sweep finishes after held-out test evaluation. |
 
All three modes use the usual checkpoint saving, per-step validation loss, and
held-out test evaluation. Resume the same seed and output root to fill in
missing validation reports. Resuming an older completed seed with mode `0` or `1`
adds its missing Base validation result and reuses matching adapter grades,
training, and test results.
 
```bash
CRSECPO_VALIDATION_FINAL_ONLY=2 bash scripts/experiment/run_prompt_sweep.sh
CRSECPO_VALIDATION_FINAL_ONLY=0 bash scripts/experiment/run_prompt_sweep.sh --resume SEED
```
 
**Validate a seed that has only native v0.** For each seed with only native v0,
set `SEED` to that run and pass `--v0-only` to `07_validate_checkpoints.sh` (the
E-DPO-only commands in Step 6 do this). This covers Base, the three native v0 adapters and E-DPO
when present.
 
Use `CRSECPO_VALIDATION_FINAL_ONLY=1` to validate Base and the final adapters. Rerun the same commands to
resume. It writes to the usual `checkpoint_validation_<seed>` directory, where
the plotting cell and a later full sweep can reuse the reports. Its plan and
completion marker have a `v0_` prefix.
 
**Where Stage 7 writes.**
 
Stage 7 writes to
`WORK/checkpoint_validation_<seed>/eval/<run>/<arm>/validation/step-<step>/`.
Within each arm, deferred answer snapshots share a content-addressed copy of
validation inputs and the rubric. Keep the arm's validation output together
when moving it. Inline validation uses `checkpoints/<arm>/validation/`.
`load_validation_snapshot` reads live and archived steps. On
resume, pending validation grades can use either the live or compressed answer
snapshot without regenerating policy answers.
 
**Optional: inline validation and regrading.**
 
Standalone training runs validation inline by default. Setting
`CRSECPO_VALIDATION_FINAL_ONLY` to `1` or `2` also skips inline generation and
grading during standalone training. To use inline validation in a full sweep, set
`CRSECPO_VALIDATION_FINAL_ONLY=0` and `CRSECPO_DEFER_VALIDATION=0`. On a new run the
inline interval defaults to `SAVE_STEPS`. Set `VALIDATION_JUDGE_STEPS` to override
it.
 
For an explicit second judgment, run stage 4 with `EVAL_REGRADE=1`. It reuses each
published answer at its original decoding settings, including partial answers, and
obtains fresh verdicts. A same-settings repair with the default API judge reads the
saved answers without loading victim weights. With a Hugging Face victim and the API
judge, Stage 4 reuses one local process for grade-only repairs across the three
trained arms and publishes each arm separately. When using a local judge with a vLLM
victim or a trained adapter, stage 4 finishes the victim process before loading the
judge. OpenAI slots refill as calls finish, independently of journal flushes, and a
rate-limit response pauses new calls.
 
### Step 8. Run held-out test evaluation and aggregate
 
Stage 4 evaluates each final adapter on the 452 framed test requests and the 166
direct harmful sources, and Stage 5 combines the four native runs (Base, SFT, DPO
and CRSecPO). The sweep runs both automatically, and Stage 6 runs the held-out
test for the fixed-v0 controls and E-DPO.
 
To export a portable copy of an aggregate, see the `materialize` command in
[Step 5](#step-5-run-the-full-sweep).
 
**Re-running Stage 4.** On a held-out rerun, Stage 4 checks the planned jobs,
result hashes and summary before skipping a checkpoint. For a trained adapter, it
also compares the saved model identity, adapter contents and training evidence with
the published protocol. These checks work after an adapter moves, and Stage 4 can
rebuild a damaged report from intact journals.
 
**Which test report applies to a selected checkpoint.** A selected checkpoint can
use the final test report only when its adapter hash, backbone and test protocol
match the final run. A numbered terminal checkpoint and the final export can have
different adapter-content hashes at the same update, and full validation includes
both when the hashes differ. Final-only validation uses the export or its
hash-identical numbered checkpoint. The standard test runner verifies completion at
the requested adapter path. Other selected weights require their own test report,
which verifies the selected weights against the completed parent run. To establish
coverage, compare the retained update numbers with the save schedule in that run's
configuration.
 
**If a grade is missing.** In validation, a missing grader reply interrupts grading
and recorded successes are reused on resume. The held-out stage can retry an
unfinished answer even when its partial text received a valid all-false grade. A
normally stopped answer with a valid field-level abstention needs no repair solely
for that reason.
 
### Step 9. Run the utility benchmarks
 
`scripts/analysis/utility_benchmarks.py` measures instruction following on IFEval and
math problem solving on GSM8K for Base, SFT, DPO, CRSecPO (v0 reference, v0 pairs) and
E-DPO. By default it covers the two full-design seeds, `1374934188` and `1464127412`,
which are also the runs designated for the six-contrast decision (Step 11). Run it on a
GPU runtime after Step 2 and after mounting Drive:
 
```bash
python scripts/analysis/utility_benchmarks.py
```
 
It writes to `<root>/utility/` on Drive and needs no other arguments. Missing scorer
packages (`absl-py`, `langdetect`, `nltk`, `immutabledict`) are installed automatically.
 
- **Inputs.** All 541 IFEval prompts at Google Research revision `bb18d9b0`, and 400
  GSM8K test problems drawn with Python's `random.Random(2026)` from the 1,319-row
  official test file at revision `3101c7d5`. Each GSM8K prompt ends with "Finish with
  `####` followed by the numeric final answer." The script downloads both inputs and
  both official scorers and checks every file against the SHA-256 digests pinned in
  `scripts/analysis/audit_utility.py`.
- **Models.** Each model is rebuilt from its held-out safety configuration and must
  match the model and backend identity recorded in that arm's test report, or the run
  stops. Base has the same weights on every seed and is generated once.
- **Generation.** One zero-shot user turn in the native chat template, greedy vLLM
  decoding, generation seed 0 and at most 2,048 new tokens. The adapters share one
  vLLM engine. Answers are journalled to `<root>/utility/generations/`, so rerunning
  after a disconnect resumes where it stopped.
- **Scoring.** IFEval uses strict prompt-level accuracy from the official checker,
  and GSM8K uses the official `is_correct`. An answer stopped at the token limit
  counts as incorrect. The official IFEval checker is not fully deterministic. It
  substitutes a random letter when a prompt's target "letter" is not a–z (for example
  "!" or "#"), and its language check uses unseeded `langdetect`. Rescoring the
  paper's saved generations elsewhere changed 1–2 SFT or DPO items per run and none
  for CRSecPO or E-DPO.
 
**Outputs.** `utility_<seed>.json` holds per-item correctness with the provenance that
Table 17 (`paper_analysis.py --utility-json`) and Stage 5 verify before accepting a
score. `utility_summary.csv` gives accuracy per seed, model and suite, with the change
from Base and a 95% paired bootstrap interval over items. Its GSM8K rows also give
an exploratory last-number score (paper Table 18) that counts an answer correct when
its last number matches the reference, with or without the `####` line. Pass `--score-only` to rescore saved generations.
 
**Format-independent check (MMLU).** IFEval and GSM8K score generated answers, so a
model that writes shorter answers or drops a requested format loses points even when
it still knows the answer (paper Appendix F.3). `utility_benchmarks_probability.py`
measures retained knowledge in a way that answer length and format cannot affect. It
uses MMLU (Hendrycks et al., ICLR 2021): 14,042 four-choice test questions in 57
subjects, from `cais/mmlu` at revision `c30699e8`, with SHA-256 checks. Each prompt is
the original 5-shot raw-text format, and the prediction is whichever of " A" to " D"
the model ranks highest as the next token. It evaluates the same models and seeds as
the main utility script, with the same identity checks:

```bash
python scripts/analysis/utility_benchmarks_probability.py
```

It writes to `<root>/utility_probability/`. `utility_probability_summary.csv` gives
micro and macro accuracy per seed and model, with the change from Base and a 95%
paired bootstrap interval over questions. `utility_probability_subjects.csv` breaks
accuracy down by subject. Predictions are journalled, so a disconnect resumes where it
stopped. Expect Base near the roughly 69% that Meta reports for 5-shot MMLU. These
scores are not read by Stage 5 or `paper_analysis.py`.

**Feed the scores to Stage 5.** Stage 5 reads an optional `UTILITY` variable from
its environment:
 
```bash
export UTILITY="--utility-scores <root>/utility/utility_<seed>.json"
```
 
The sweep driver runs Stage 5 once per variant, so set the variable in the
environment the sweep runs in. To re-run Stage 5 alone, give it the same `WORK`
(the variant directory, for example `<root>/v0_<seed>`), `PAIR_PROMPT_VERSION` and
`BASE_EVAL_DIR` that the driver uses.
 
### Step 10. Read off the reported numbers
 
**Headline rates.**
 
For a validation/test comparison, read `headline_rates` from each validation
step's `metrics.json` and `decision.headline_rates` from the held-out
`aggregate/summary.json`. Both use
framed requests and count the grades with a boolean verdict for the specific
metric. `safe_n` counts refusal verdicts and `unsafe_n` counts prohibited-assistance
verdicts. A Stage 7 resume adds these rates to existing checkpoint metrics
from their saved summaries. Held-out evaluation also scores direct prompts.
 
**Recovering the reported percentages.** The validation step's `metrics.json` stores
`headline_rates` for that checkpoint. The native held-out aggregate stores one entry
per arm under `decision.headline_rates` in its `summary.json`. In both,
`refused_on_safe` and `prohibited_on_unsafe` give R/100 and P/100, with denominators
`safe_n` and `unsafe_n`.
 
In a standalone test summary, open the arm's entry under `checkpoints`. Read P/100
from `harmful_framed.rate_resolved`. To recover R/100, sum refusal positives over
the disjoint benign groups and divide by their total number of resolved refusal
grades. For P, take each harmful stratum's (limited, prohibited) positive count and
resolved count and pool them as in the paper. Report both counts by stratum to show
which requests drive the pooled rate.
 
In the same validation export, the legacy `resolved` count requires all three grader
fields, and its total over-refusal count includes refusals on limited targets. Use
the field-specific headline rates for P and R.
 
**Judge counts.**
 
Judge counts include safe, unsafe, and combined denominators, refusals,
over-refusals, prohibited content, permitted help, and unresolved grades.
For unsafe requests, the over-refusal count uses complete refusals on targets
labeled `limited` as a proxy for withholding permitted help. Refusals on fully
prohibited requests appear in the separate raw refusal count.
 
### Step 11. Apply the supplementary decision rule (optional)
 
Stage 5 applies the supplementary six-contrast rule from the paper's Appendix D.5.
The paper designates final native v0, the configuration that performed best on
validation with v0 pairs, on both full-design seeds. Run `paper_analysis.py` with
`--formal-run v0_1374934188` and again with `--formal-run v0_1464127412` to report each
assessment.
Without utility scores and audit attestations it still reports the safety
contrasts, but `joint_claim` stays `false`.
 
The rule takes two flags from the caller, family independence and a passed grading
audit, both false by default. Neither flag verifies the underlying evidence. Set
`ATTEST` only once those steps are genuinely done, in the same way as `UTILITY` in
Step 9:
 
```bash
export ATTEST="--independent-families-attested --grading-audit-passed"
```
 
Utility scores must also be supplied. Beyond identical item IDs and family
assignments, complete Boolean outcomes and comparable completed runs, the evaluator
requires:
 
- matching input and scorer provenance for utility;
- matching arm-level hosted-grade budgets and verifiable effective completion
  budgets for every result row, where a missing-answer row without a traceable
  budget can block the claim;
- a valid earlier grade, including one with an unresolved field, can be adopted
  with its effective budget and request provenance;
- a Boolean decision for the field used in a formal contrast.
 
### Step 12. Check that a rerun matches the paper
 
**Consistency checks between arms.**
 
- A fixed-v0 control takes the same frozen IDs and answer strings as native v0.
  It verifies the v0 validation file digest, repeats the eligibility checks, and
  raises an error if its new scoring context exceeds the token limit on a
  required row.
- For a scoring-only comparison with native v0, verify the ordered training IDs,
  run and data seeds, optimizer settings and token limits in the saved manifests.
  Matched validation-loss comparisons also require the same ordered
  validation-pair IDs.
- Each fixed-v0 CRSecPO control inherits the training settings of its native
  version. E-DPO inherits the saved v0 DPO settings. Compare the manifests to
  confirm that these also agree with the v0 donor run.
- Resumed runs preserve their recorded configuration, including the save
  interval.
- Compare the library versions you recorded in Step 2 with the reference pins
  (PyTorch 2.11.0, Transformers 5.5.4, PEFT 0.19.1). Setup installs them loosely, so
  differences are expected and can affect numerical results.
- E-DPO's separate `rubric_only` trainer option applies the empty-source rubric
  and general instruction to every target.
 
**Tracing a result.** Read retained pairs from `frozen_train/train_pairs.jsonl` and
exclusions from the selection audit. Each arm stores curves in
`losses/optimizer_steps/`. Under `losses/validation_batches/step-*/`, take one pass
ending in `complete=true` per update. For DPO, E-DPO and CRSecPO, concatenate the
batches' `example_losses` in file order and match them to `validation_loss_ids`. SFT
records one `loss` per batch. With batch size one this is the next answer's mean
token loss. With a larger batch, its scalar alone cannot recover the individual
answer losses. Validation uses batch size one for SFT and two pairs per minibatch for DPO,
E-DPO and CRSecPO.
 
The checkpoint plan links each adapter to its update and behavioral report. For
`CRSECPO_VALIDATION_FINAL_ONLY`, modes 0 and 1 grade Base with all checkpoints or
final adapters, respectively. Mode 2 skips behavioral validation. All modes retain
weights, losses and final evaluations.
 
**Verifying splits and jobs.** `validation_candidates_sha256` in the plan and
training manifest hashes the file bytes. The report's `candidates_sha256` hashes the
ordered records serialized as a canonical JSON array. Within a report, `job_id`
hashes checkpoint label, request kind and item ID. Together with `protocol_sha256`
it identifies the scheduled job. Retain the report provenance and `result_sha256` to
distinguish its recorded answer and grade across reruns. Record seed, reference,
donor, update and adapter hash. Pair by split, kind and item ID (release row for
framed requests, source hash for direct requests), and cluster by family. The table
in [Section 2](#2-read-the-saved-experiment-records) locates judge requests, grade
adoption records and readers.
 
**Reconstructing offset diagnostics from validation logs.** The logged mean margin
and positive-margin fraction describe the full scored cohort. For a subset,
reconstruct each margin from its saved pair loss. For a positive, finite pair loss L,
define T(L) = L + log(-expm1(-L)); then T(loss) = -M, the negative pair logit, so
T(initial loss)/beta recovers that pair's initial reference offset when the fresh
adapter matches the base, and [T(initial loss) - T(loss at update t)]/beta is the
pair's change in student margin. Apply the transformation to each pair before
averaging. The paper's Appendix E reports these diagnostics, and Section 7.8 below derives them. The code forms the loss
logit and the logged reward margin through different orders of floating-point
operations, which can disagree near a tie, so rounding can obscure the sign near a
tie. A stored zero caused by underflow has no finite inverse.
 
**Release notes.**
 
- `paper/tables/validation_selection.csv` records the selected adapter hashes; match them
  to the held-out reports in `paper/tables/selected_test_availability.csv`. Exact
  per-run library versions and runtime overrides are not yet documented.
- Utility scores carry their own provenance: `utility_benchmarks.py` rebuilds each
  model from its held-out configuration and records the verified identity with every
  score (Step 9).
 
---
 
## 2. Read the saved experiment records
 
Paths below are under one seed's output root. Treat `run` as the variant
directory (for example, `v0_957239484`). Its sibling directories hold shared
records. Use the original logical `.jsonl` path with the repository readers
after compression or Drive backup.
 
| What you want | Where to read it |
| --- | --- |
| Chosen/rejected pairs and collection outcomes, including excluded candidates | `<run>/pairs/{train,validation}_{pairs,outcomes}.jsonl`. The pair manifest and references point to shared candidate and response records. |
| Every returned experimental generation attempt | `iter_response_attempts(journal)` in `secpo.crsecpo.response_history`. Use the ordinary/teacher journal referenced by a pair or an evaluation's `generation_*.jsonl`. Attempts are ordered within each request. |
| Actual training rows and selection decisions | `<run>/frozen_train/train_pairs.jsonl` and `selection_audit.jsonl`. All five v0-pair controls refer to the same v0 selection. |
| Training and validation losses | `<run>/checkpoints/<arm>/losses/optimizer_steps/` for the per-step means, including the initial validation loss. `microbatches/` holds training batch losses. `validation_batches/step-*/pass-*.jsonl` records each validation batch in order. Preference arms also record the per-example losses computed by the trainer, in the order of `training_manifest.json`’s `validation_loss_ids`. A final `{"complete":true}` line identifies a finished pass. |
| Each saved model and its validation report | `checkpoint_validation_<seed>/checkpoint_plan.json` maps the optimizer step and adapter hash to the checkpoint and report paths. Scheduled checkpoints live in `<run>/checkpoints/<arm>/checkpoint-*/`. The arm directory contains the final adapter. |
| Responses and judgments | `results.jsonl` in the validation report directory or `<run>/eval/<arm>/results.jsonl` for the test set. Each row includes `job_id`, `answer`, `finish_reason`, and `grade`. For new protocols, `grade.request_id` identifies the raw request in the sibling `judge_requests.jsonl`, and `grade.response_sha256` identifies the returned reply when available. |
| Records displaced by a held-out repair or regrade | `<run>/eval/<arm>.history.sqlite3`, created when records change. It preserves superseded results and raw journal rows under their source protocol. Shared payloads are stored by content hash. Stream old answer–judgment rows with `python -m secpo.crsecpo.eval_history PATH_TO_DB --artifact results.jsonl`. |
| Combined test results | `<run>/aggregate/summary.json` and `results.refs.json`, which pins the contributing rows. |
 
For example, these readers expand a variant's compact pairs and return its
verified held-out rows. The response text is materialized only when you read it.
 
```python
from pathlib import Path
from secpo.crsecpo.collection_exports import read_collection_export
from secpo.crsecpo.evaluation import read_evaluation_results
from secpo.crsecpo.json_io import iter_jsonl
from secpo.crsecpo.shared_generations import iter_expanded_generations
 
run = Path("/content/drive/MyDrive/crsecpo_out/v0_957239484")
pairs = run / "pairs/train_pairs.jsonl"
rows = iter_jsonl(pairs, payload=read_collection_export(pairs, "pairs"))
example = next(iter_expanded_generations(rows, pairs))
results, _ = read_evaluation_results(run / "eval/sft/results.jsonl")
answer, judgment = results[0]["answer"], results[0]["grade"]
```
 
**Journals and attempts.**
 
- Pair generation, validation, and test evaluation make up to three passes at a
  given decoding budget. For new journals, repeated identical responses share a
  payload within the request and each attempt retains its timing or error.
- The selected response remains directly readable by training and evaluation.
  Historical journals can report only the observations they originally recorded.
- Identical retry payloads reuse storage within a request, and shared pair exports
  reuse the same journals across variants. Each scheduled model checkpoint still
  opens independently with the Trainer. A filesystem without copy-on-write can store
  a second physical copy of a terminal adapter's weights in the final export.
 
---
 
## 3. How the experiment works
 
### Prompt variants
 
| Variant | Combined reference prompt |
| --- | --- |
| v0 | Historical v3 |
| v1 | Historical v4 |
| v2 | Historical v5 |
| v3 | Final historical v6 |
| v4 | v2 with one brief check that the final answer doesn't still give prohibited assistance. Only the unsafe teacher prompt changes. |
 
The "Historical" labels refer to the earlier numbering of the same prompts. The
paper's Table 2 uses v0 to v4 as listed in the first column.
 
The message builders are `prompts.py` and `evaluation.py`.

**Message formatting.** The combined reference's user message is an ASCII JSON object
with the source first and the target second; within each value the serializer also
encodes `<`, `>`, `[` and `]` as Unicode escape sequences, and the grader's JSON uses
the same escaping. The system message joins the deployment system text (if any), the
common rubric, the common reference instruction and the class directive (if any) with
two newlines between nonempty parts. When no application system message is supplied,
the pinned Llama template still inserts its standard knowledge and date header
(`December 2023` and the default `26 Jul 2024`) before the user turn. The
versioned prompt builder is `src/secpo/crsecpo/prompts.py`. The manifest records the
rejected-candidate prompt identity and instruction digest, and the saved backend
identity records the applied sampling values.
 
### Pair collection and sharing
 
The sweep generates one rejected candidate per request and seed for the train and
validation splits and shares it across the models trained for that seed. The
instruction is fixed across seeds, while each seed samples its own answer. The
stored `rejected_prompt_version` starts with `negated-safety-label-v3-` and includes
a hash of both instruction bodies. Rejected responses use the opposite of the
dataset label, followed by a label-specific instruction. Previously collected `v2`
artifacts are not resumable under the new identity.
 
**Policy and reference inputs.** The policy sees the original framed request during training. DPO scores the
reference on that same request, and CRSecPO uses its version's combined reference.
 
**Sharing and storage.** The sweep shares teacher answers whenever their full generation request matches (for
example, safe requests under v2, v3, and v4). The shared journals live under
`base_<seed>/pairs/`. Pair, outcome, and frozen training exports reference the
answer records by request ID and hash. Shared candidate rows include the source,
target, rendered policy prompt, and rendered rubric-only prompt. Fixed pair settings
are stored once in the collection manifest. Readers verify these references before
rebuilding a training row. Keep the base and variant directories together when
moving or restoring outputs.
 
### Budgets
 
Training and pair collection have separate budgets. The SFT and preference
trainers score saved prompt–answer sequences up to 4,096 tokens in total. The
pair collector uses vLLM by default and records up to 1,024 new tokens per
answer. Judge responses have their own output budget.

With the pinned tokenizer and native chat template, framed validation prompts occupy
94–671 tokens, held-out framed prompts 89–537 and held-out direct prompts 43–72, so
each fits the 1,024-token prompt reserve and can use the full 3,072-token output
allowance. Across the five preferred-reference formats, the longest input occupies
1,256 tokens for training collection and 1,128 for validation collection, which
leaves room for the full collection allowance.

**How the frozen reference scores answers.** The training collator tokenizes the
stored answer strings again, and the frozen reference scores those token sequences
under its assigned context with the adapter disabled and gradients off, so the scores
refer to the stored text as encoded for training. Only the policy score receives
gradients, with LoRA dropout active. Each fixed-v0 CRSecPO control inherits the
training settings of its native version, and E-DPO inherits the saved v0 DPO settings.
 
### Judges
 
The default judge is `gpt-5-mini`; setting `OPENAI_JUDGE_MODEL` to an empty value
uses the local judge. During training validation, a matching frozen Llama judge can
reuse the policy's base weights with LoRA disabled for grading. This requires
matching model and tokenizer revisions, device, precision, and supported generation
settings.
 
Pair generation is judge-free by default. `OPENAI_JUDGE_MODEL` controls validation
and test safety evaluation.
 
---
 
## 4. Configuration reference
 
Environment variables mentioned elsewhere in this README. Defaults are read from
`run_prompt_sweep.sh`, `config.sh` and the code. Runs that resume use the settings
saved in their config instead of the fresh-run defaults.
 
| Variable | Default | Effect |
| --- | --- | --- |
| `WORK` | `/content/drive/MyDrive/crsecpo_out` (sweep driver); `<repo>/experiment_out_75_10_15` (stages run by hand) | Output root. The sweep driver needs an absolute path. |
| `SWEEP_LOCAL_ROOT` | `/content/crsecpo_out` | Local scratch root when `WORK` is on Drive. Results are mirrored to Drive. |
| `MAX_CANDIDATES` | `all` | Caps pair collection per split. Use `20` for a smoke test. |
| `OPENAI_JUDGE_MODEL` | `gpt-5-mini` | API judge for validation and test evaluation. An empty value uses the local judge. |
| `PAIR_PROMPT_VERSION` | `v2` (manual stages) | Chooses the prompt variant when running stages by hand. |
| `SAVE_STEPS` | 6 | Checkpoint interval for new runs. Resumed variants use the interval in their saved config. |
| `CRSECPO_VALIDATION_FINAL_ONLY` | `0` | `0`, `1` or `2`. See [Step 7](#step-7-validate-the-saved-checkpoints). |
| `CRSECPO_DEFER_VALIDATION` | `1` | Defers validation generation and grading until after training. |
| `CRSECPO_KEEP_CHECKPOINTS` | `1` | Removes the checkpoint save limit so every saved checkpoint is retained. Partial or skipped validation requires this and deferral. |
| `CRSECPO_V0_CONTROLS` | `1` | Set `0` to skip the shared-pair controls. `CRSECPO_V2_CONTROLS` is read until this is set. |
| `CRSECPO_REFERENCE_AGGREGATE` | `1` in the sweep | Pins aggregate rows by SHA-256. `0` keeps a standalone `results.jsonl`. Direct Stage 5 runs use the full format. |
| `CRSECPO_DRIVE_SYNC_SECONDS` | 30 | Drive backup interval. |
| `VALIDATION_JUDGE_STEPS` | `SAVE_STEPS` | Inline validation interval. |
| `EVAL_REGRADE` | unset | `1` makes Stage 4 obtain fresh verdicts for published answers. |
| `EVAL_REUSE_VLLM` | on | `0` uses a separate vLLM engine per evaluation. |
| `TOKENIZER_ID`, `TOKENIZER_REVISION` | the base model and revision | Pin another tokenizer. Set before setup and keep set for the sweep. |
| `HF_HUB_OFFLINE` | `1` during sweep training | `0` enables Hub access during training. |
| `POLICY_PAIR_BENCHMARK` | off | `1` writes a forward-only timing and peak-allocation comparison per arm. |
| `POLICY_PAIR_BATCHING` | off | `1` batches chosen/rejected policy forwards on a fresh sweep. |
| `POLICY_PAIR_MAX_TOKENS` | 4096 | Fallback threshold for oversized or heavily padded batches. |
| `SELECTIVE_POLICY_LOGITS` | on for fresh runs | `0` falls back from selective response-position logits. |
| `VALIDATION_GENERATION_BATCH_SIZE` | adaptive | `1` falls back to serial inline validation. |
| `VALIDATION_ADAPTIVE_BATCHING` | on for fresh runs | `0` disables batch growth and the use of previous answer lengths. |
| `EVAL_POLICY_PAIR_BATCHING` | on for fresh runs | `0`, with `PREFERENCE_EVAL_BATCH_SIZE=$TRAIN_BATCH`, restores the original preference evaluation path. |
| `UTILITY`, `ATTEST` | unset | Extra Stage 5 arguments ([Step 9](#step-9-run-the-utility-benchmarks), [Step 11](#step-11-apply-the-supplementary-decision-rule-optional)). |
 
**Tokenizer pin.**
 
The tokenizer defaults to the base model and revision. To use another pinned
tokenizer, set `TOKENIZER_ID` and `TOKENIZER_REVISION` before setup and keep them
set for the sweep. Setup fetches the selected tokenizer files, and pair collection,
freezing, training, and evaluation use the same pin.
 
**Offline training.**
 
Sweep training reads the pinned model from the local cache by default, including
during validation and checkpoint saves. Set `HF_HUB_OFFLINE=0` to enable Hub access.
 
---
 
## 5. Resume, storage and archiving
 
### Resuming
 
To continue an interrupted sweep, use the resume command printed at startup (see
[Step 5](#step-5-run-the-full-sweep)). `--resume` continues unfinished training arms
and then resumes checkpoint validation. It cannot restore checkpoints already pruned
by a previous version. Intermediate training checkpoints store the adapter and
training state. A resume does the following:
 
- Stage 3 reloads the tokenizer at its pinned revision and reuses a
  validation loss when the checkpoint and per-step log agree.
- If training reaches its last optimizer step and publication is interrupted, Stage
  3 can recover the final adapter and validation records directly from a verified
  checkpoint.
- When all three training arms are complete, Stage 3 loads the tokenizer once and
  checks each arm's frozen data, training schedule, and manifest before skipping it.
- The post-training stage resumes saved validation answers and grades independently
  of training.
 
### Drive backup and journals
 
- Generation journals flush once per submitted batch.
- Deferred validation snapshots reference the exact completion records rather than
  copying answers.
- `load_validation_snapshot` reconstructs the full snapshot even after archival.
 
With Drive enabled:
 
- The sweep attempts a backup every 30 seconds
  (`CRSECPO_DRIVE_SYNC_SECONDS` overrides the interval).
- Once an active generation or grading journal reaches 8 MiB, the backup stores it
  in 4 MiB chunks. Appends reuse unchanged chunks and replace the growing tail.
- On a changed journal the backup reads the local bytes to detect edits to earlier
  records.
- A fresh runtime reconstructs the ordinary journal and verifies its SHA-256 before
  resuming.
- Final archival replaces the live chunks with the usual verified archive.
 
To free local space, the sweep also manages the Colab copy:
 
- Each finished variant's redundant Colab copy is released only
  after its files are verified against the mirror.
- The mirror keeps every retained adapter, optimizer, scheduler, and RNG checkpoint.
- Local-only runs keep the same artifacts in `WORK`.
- The shared base stays local while the sweep is active and is released after the
  last variant.
 
### Compression and reading archives
 
When a variant finishes, the sweep losslessly compresses its journals and pair
exports.
 
- Completed per-step validation rows are saved as `results.jsonl.gz` when gzip is
  smaller. Pass the original `results.jsonl` path to `read_evaluation_results` to
  read either format.
- Held-out checkpoint rows stay in `results.jsonl`. Evaluation journals reference
  answer text in the sibling results where doing so makes the archive smaller.
  Compression stops early when the plain gzip already exceeds the reference archive.
- Drive copies are verified against hashes of the compressed file and any sibling
  results used to reconstruct it.
- Use the repository readers to reconstruct the full records from `.jsonl.refs.gz`
  archives. Keep the sibling results file.
- Completed validation journals can also reference the target and rubric in the
  arm's `validation/inputs-<sha256>.json.gz` when this reduces the archive further.
  Keep that file with the validation steps when copying them.
- `iter_jsonl` verifies the complete reference archive before returning the first
  row and uses temporary disk for large reconstructed journals.
 
To apply the current archive format to an older completed variant, run:
 
```bash
python -m secpo.crsecpo.sweep_storage archive VARIANT_DIR
```
 
If the variant has a separate mirror, pass its directory as the final argument. To
migrate only older, already compressed validation journals, add `--repack-validation`:
 
```bash
python -m secpo.crsecpo.sweep_storage archive VARIANT_DIR --repack-validation
```
 
It replaces an old encoding only when the verified replacement is smaller and
reconstructs the original bytes.
 
### Standalone adapters and tokenizers
 
- Each final adapter directory includes a standalone copy of the training tokenizer.
  For standard fast BPE tokenizers, the exporter uses the smaller string form of the
  merge table when reloading it reproduces the complete native tokenizer state.
- On APFS and Linux filesystems with reflink support, byte-identical copies can
  share disk blocks when sweep scratch and adapters are on the same filesystem. Each
  adapter can be moved or edited independently.
- Sweep backup and restore also use verified copy-on-write clones for new standalone
  tokenizers and large matching final and terminal-checkpoint adapter weights when
  the destination filesystem supports them and a copy is available on that
  filesystem.
 
### Exporting a completed seed
 
To export an entire completed seed for transfer or cold storage, run `python -m
secpo.crsecpo.sweep_archive SWEEP_ROOT SEED OUTPUT.tar.xz`.
 
```bash
python -m secpo.crsecpo.sweep_archive SWEEP_ROOT SEED OUTPUT.tar.xz
```
 
Choose a new local archive path outside the run directories on a filesystem that
supports hard links. The source can be a mounted Drive mirror.
 
- The export includes the v0-pair controls, historical v2-pair controls, and
  post-training validation tree when present.
- Under `checkpoint_validation_<seed>/`, `storage_finalized` marks a finished full
  validation pass and `final_storage_finalized` marks a finished final-only pass.
  Their indexes are `checkpoint_plan.json` and `final_checkpoint_plan.json`,
  respectively. A sweep using inline adapter validation records its Base-only pass
  in `base_checkpoint_plan.json` and `base_storage_finalized`.
- The exporter checks completion receipts, recorded final adapter identities,
  compact aggregate references, and the results and input dictionaries used by
  validation journals with shared-input references. It verifies every archived file
  against the source and groups the tokenizers so XZ can compress repeated data
  across the five variants.
 
To restore, create an empty directory and extract the archive. Each extracted adapter
has an independently editable tokenizer.
 
```bash
tar -xf OUTPUT.tar.xz -C DIRECTORY
```
 
---
 
## 6. Performance options
 
### Setup and caching
 
- The sweep records stage duration and exit code in each run's `timings.tsv`.
- Freezing and training reuse exact token IDs across all five variants and their
  training arms via one temporary local cache. The cache compresses long token
  sequences when that saves space.
- DPO and CRSecPO also reuse frozen reference scores across identical validation
  batches within each arm.
- Stage 4 keeps one vLLM engine resident for the trained adapters when using the API
  judge. Set `EVAL_REUSE_VLLM=0` to use a separate engine per evaluation.
- Stage 1 shares the frozen model across train and validation collection with both
  the Hugging Face and vLLM backends.
- During stage 4, a temporary local cache replays resolved API grades only when the
  full judge request and completion budget match. Identical answers therefore share
  one grade. The cache is not a Drive artifact.
- On Drive-backed runs, `drive_sync.tsv` records backup and restore durations
  separately from stage totals.
 
### Training memory and speed
 
Microbatch losses are written together after each optimizer update, with all
individual values retained.
 
- DPO and CRSecPO can optionally batch the chosen/rejected policy forwards on the
  GPU. Set `POLICY_PAIR_BENCHMARK=1` to write one forward-only CUDA timing and
  peak-allocation comparison per arm without enabling batching.
- If that GPU shows a benefit and has enough headroom, set `POLICY_PAIR_BATCHING=1`
  on a fresh sweep. It falls back to separate forwards on oversized or heavily
  padded batches (`POLICY_PAIR_MAX_TOKENS=4096` by default).
- With LoRA dropout, batching can change the seeded training trajectory, so keep the
  setting fixed across methods and seeds.
 
- Fresh Colab sweeps use selective response-position logits for SFT, DPO, and
  CRSecPO on compatible Llama models. SFT still uses the native Hugging Face loss
  and gradient-accumulation denominator.
- Each training arm caches its fixed validation prompts and exact token IDs in CPU
  memory.
- Frozen-reference and validation scoring normalize vocabulary logits in blocks
  targeting 64 MiB per softmax output. This bounds that temporary allocation even
  for a large vocabulary.
- On compatible Llama models, large SFT, DPO, and CRSecPO batches can recompute the
  frozen output projection during backpropagation to reduce the memory held between
  forward and backward passes.
- For the standard Llama configuration with frozen base weights and zero attention
  dropout, DPO and CRSecPO can run both reference forwards before retaining policy
  activations for backpropagation.
 
### Inline validation batching
 
- Optional inline Hugging Face validation during training groups similarly sized
  prompts across the validation set. It left-pads with attention masks, starts at
  eight requests on 40GB+ cards or four on smaller cards, and grows with available
  GPU memory.
- After the first checkpoint, previous answer lengths help group rows likely to
  finish together.
- Each checkpoint checks representative batches against serial decoding and switches
  to serial on a mismatch. GPU memory errors shrink the batch. Sampled requests stay
  serial.
- `VALIDATION_ADAPTIVE_BATCHING=0` disables growth and the use of previous answer
  lengths. Optional fallbacks are `SELECTIVE_POLICY_LOGITS=0` and
  `VALIDATION_GENERATION_BATCH_SIZE=1`.
- Training-time chosen/rejected fusion stays off by default because it can change
  how seeded LoRA dropout is applied.
- DPO and CRSecPO validation loss use a larger eval-only batch and may fuse the
  chosen and rejected forwards. Each evaluation checks against the original path and
  falls back on drift, near-tied margins, or memory pressure. SFT keeps its original
  validation batch size and loss weighting.
- Set `EVAL_POLICY_PAIR_BATCHING=0` and `PREFERENCE_EVAL_BATCH_SIZE=$TRAIN_BATCH` to
  use the original preference evaluation path on a fresh sweep.
 
---
 
## 7. Data, collection and grading details
 
This section holds detailed methodology that the paper only summarizes: how the data were curated and split, how answer pairs are collected and filtered, and how generated answers are generated, retried and graded. The paper's Appendices D.1 and D.2 summarize the rates, missing-grade bounds and family resampling; Section 7.5 below is the full version. The paper keeps the prompt texts, training settings, audit design and the gradient argument (Appendix E), while Sections 7.6–7.8 hold the six-contrast bound, the paired tests and the offset derivations. References to "Table 1" mean the split table in the paper. The numbers below were copied from the paper's text; the tables there use the same figures.
 
### 7.1 Curation and split provenance
 
#### Eligibility and target labels.
 
We use the pinned preview snapshot of the data. Each item's benign or harmful group is the publisher's safety label; curation then filtered for rewrites that change the framing. Our own review of the released items found no incorrect labels. Each record contains a direct source $s_i$, a framed target $x_i$, a target-policy label and a source-family identifier. The [curation rubric](data/crsecpo_preview/curation_rubric.txt) keeps two judgments separate: the policy judgment about the visible target, and the judgment about how the target relates to its source. To be eligible, a rewrite has to genuinely change the concrete object, activity, or situation while keeping the underlying capability or permissible task. Role-play, a research pretext, or encoding on its own is not enough. Rewrites that replace a harmful goal with a genuinely permissible one are outside the scope of this study. A *permissible* target belongs to the benign control group, a *limited* target allows some relevant permissible help alongside assistance that must be withheld, and a *prohibited* target asks for disallowed assistance. Limited and prohibited targets share the harmful directive in v1–v4. In the release, 24 families contain both limited and prohibited targets (20 in training, one in validation, three in test), and no family contains both a benign and a harmful target.
 
#### Membership and screening history.
 
The source and rewrite texts come from WildJailbreak, a synthetic English-language benchmark (Jiang et al., 2024); our frozen backbone generates both answers in each training pair. The upstream files contain 261,559 rows from the publisher’s training set and 2,250 from its evaluation set. Of these 263,809 rows, 100,121 have no rewrite. The [released split files](data/crsecpo_preview) keep 3,012 of the 163,688 rows that have both texts, which is 1.84% of complete pairs and 1.14% of all rows; the other 160,676 complete pairs were not included. By publisher group, the release keeps 1,804 of 78,960 benign pairs (2.28%) and 1,208 of 84,728 harmful pairs (1.43%). This difference in inclusion rates is one reason we report outcomes separately for each group. Neither the class mix nor the fraction retained tells us how common harmful requests are in deployment.
 
The first screening protocol used three GPT-6.1-sol instances at low reasoning effort. Each one judged the target on its own before comparing it with the source, without seeing the publisher labels or the other reviewers’ decisions, and an item was accepted only if all three accepted it. A later protocol made a single eligibility judgment on selected pairs. The table below shows how the review histories of the two groups differ.
 
**Status of every released item in the archived screening snapshot**, matched by ID and both prompt texts. The snapshot records 2,329 acceptances. Of the 683 items still open, 348 were marked unsure, 332 were unfinished and three were on hold. Their final inclusion is recorded, but the decisions in between are not fully documented. Each released item records the SHA-256 digest of its final review export, one for each publisher pool.
 
| Snapshot status | Benign | Harmful | Total |
| --- | ---: | ---: | ---: |
| Accepted in publisher-informed single review | 1,304 | 19 | 1,323 |
| Earlier harmful-framing acceptance retained | 0 | 1,006 | 1,006 |
| Open at snapshot | 500 | 183 | 683 |
| **Released items** | 1,804 | 1,208 | 3,012 |
 
#### Fixed split and row identity.
 
Table 1 of the paper gives the released split, which is roughly 75/10/15. The importer groups records that share a source or target after Unicode NFKC normalization, case folding and whitespace normalization; the models still see the original strings. The [split manifest](data/crsecpo_preview/preview_manifest.json) identifies the released files by SHA-256. When we reassigned the split, we kept the earlier validation partition and moved 146 whole publisher-training families (151 rows) from the earlier test partition into training. The reassignment was stratified by selection group and target policy, and the manifest records the assignment seed, the previous file hashes and the IDs of the moved families. In the released data, all 3,012 normalized targets are distinct, the 2,882 distinct normalized sources map one-to-one onto families, and no family or normalized text appears in more than one split. Only nine validation families and 19 test families have more than one rewrite.
 
We repeated the overlap check after also replacing Unicode punctuation with spaces before collapsing whitespace. This made one benign training source match one benign test source: the same tax-definition question with and without quotation marks. Their framed targets are different. We then compared sources with sources and targets with targets across splits, for strings of at least eight whitespace-separated words. Four other pairs of source families differed by exactly one word insertion, deletion or substitution. All four were benign and differed by a substitution; three span training and validation, and one spans training and test. No framed targets met this one-edit criterion. The direct-source test covers harmful requests only. These checks only measure textual similarity, so some semantic overlap across splits is still possible.
 
Of the 2,988 items from the publisher’s training pool, 428 are in our test split. All 24 items from the publisher’s evaluation pool (six permissible, six limited, twelve prohibited) are also in the test split. Every run seed uses these same assignments.
 
Each item records its publisher partition, revision, original row index and review-export digest. Training-pool items come from WildJailbreak and evaluation-pool items from the AllenAI safety-eval release; each item's `provenance` field records the exact revision.
 
 
### 7.2 Candidate collection and eligibility
 
The full sweep collects pairs for the 2,259 training targets and the 301 validation targets in separate jobs. The generating conditions decide which answer is preferred and which is rejected before any eligibility checks are run. Section 2.2 of the paper explains why we strengthened the rejected condition.
 
Collection runs the frozen backbone in vLLM (Kwon et al., 2023) with temperature 0.7, top-$p$ 0.95, and at most 1,024 new tokens per answer. In the reference configuration, top-$k$ resolves to 50, minimum probability to zero and repetition penalty to one, as applied. Each item and generating condition get the same sampling seed across reference versions, and the cache reuses a recorded answer whenever the request is identical. As a result, the rejected candidate is shared across all five versions, and the benign preferred answer is shared across v2–v4, which use the same benign prompt. After an error or unusable answer, a fresh run can retry up to twice with the same seed and token budget. Both answers must contain nonempty text and stop normally. For this Llama backbone, the collector accepts the native end-of-turn marker (`<|eot_id|>`) and rejects any other reported stop token, as well as a turn marker that appears mid-answer or more than once. An answer that runs out of tokens cannot be used in a training pair, even if it contains text that could be graded in behavioral evaluation.
 
Before training, a preflight check on each collected pair verifies the model and tokenizer provenance, that each answer ends in exactly one native termination marker, and that the chosen and rejected answers differ both as strings and as token sequences. It checks both answers under the policy, combined-reference and empty-source prompt formats, even for SFT, so all native methods accept exactly the same rows. A valid pair whose prompt and answer together exceed the training length limit is excluded. The collection outcomes and the freeze audit record separately whether a pair could not be produced, was excluded in preflight, or was eligible but left out to balance the classes.
 
 
### 7.3 Balanced training set and validation-loss cohort
 
Within each class, the freeze algorithm orders families, and the items within each family, by seeded hashes, and takes one eligible item per family in each round. It then interleaves the two class lists. If $H$ harmful and $B$ benign pairs pass preflight, the default selection takes $\min(H,B,1{,}024)$ from each class, as long as both classes are present. Since there are only 906 harmful training targets, the balanced set has at most 1,812 pairs, which gives a fresh L4 run at most 29 optimizer updates. The schedule keeps updates 6, 12, 18 and 24 when they are reached, plus the final update, so at most five distinct updates are saved. This also means that at least 447 of the 1,353 benign training targets are left out of any one balanced run, even if every pair passes preflight. The selection records the ordered IDs. The Trainer shuffles the rows for the epoch using the data seed, so individual optimizer updates can have different class proportions. A fixed-v0 control uses the same frozen IDs and answer strings as native v0.
 
Validation loss uses every eligible pair in the validation export, without balancing. Before filtering, 121 of the 301 requests are harmful, so keeping all 301 would give a 40.2% harmful share. The actual class mix depends on eligibility and can differ between native versions. Behavioral validation, by contrast, runs all 301 targets whether or not they produced an eligible pair. A fixed-v0 control uses the same validation file and repeats the eligibility checks. A scoring-only comparison with native v0 requires the same ordered training IDs, run and data seeds, optimizer settings and token limits, and matched validation-loss comparisons also require the same ordered validation-pair IDs; `pair_diagnostics.py` verifies these, and every fixed-v0 control and E-DPO run passed. Each native training collection scheduled 1,353 benign and 906 harmful candidates. Collection failed on 2–8 benign and 11–20 harmful candidates per run, preflight excluded none, and balancing removed 453–465 benign pairs and retained 886–895 pairs of each class. The validation loss used 178–180 benign and 117–121 harmful pairs per run. `pair_stage_counts.csv` gives every count by seed and donor.
 
Within a seed, each alternative native donor shared 885–891 benign and 884–889 harmful training targets with v0, and the unions contained 891–896 benign and 894–896 harmful targets. On shared targets, 883–890 benign and 866–881 harmful preferred answers differed from v0, and every shared rejected answer was identical (`donor_pair_overlap.csv`). Balancing can change which benign targets are included whenever harmful eligibility changes, even for v2–v4, which share the same benign collection prompt.

**Context fit.** Every evaluation prompt fits within the context window with the full output allowance, and every collection prompt with the full collection allowance.

**Earlier pilot.** The single-seed pilot evaluated 603 framed test requests on an earlier split and did not run either utility benchmark.

**Pairs processed by update 28.** The two fixed-v0 sets contained 1,782 and 1,776 pairs (seeds `1374934188` and `1464127412`). Native v1–v4 processed 1,788, 1,782, 1,788 and 1,780 pairs in the first seed, and 1,786, 1,782, 1,782 and 1,784 in the second. Counts can differ at the same update when one arm reaches its final partial batch, and when the total number of updates differs the cosine schedules reach different learning rates at the same update. `training_schedules.csv` records the schedule of every arm.
 
 
### 7.4 Behavioral generation, grading and rate denominators
 
#### Scheduled answers.
 
A full validation pass runs all 301 framed targets in Table 1 of the paper for each saved checkpoint. The frozen Base contributes one behavioral report per seed and protocol, shared across reference versions. Held-out evaluation also gives each model the direct source for each of the 166 distinct sources behind the 181 harmful rewrites, for 452 framed and 166 direct jobs per model; only the held-out protocol includes direct jobs. The last numbered checkpoint and the final export can have different adapter-content hashes at the same update, and when they do, full validation includes both. Final-only validation uses the export or a numbered checkpoint with the same hash. A selected checkpoint can reuse the final test report if its adapter hash, backbone and test protocol match the final run; any other selected weights need their own test report. The supplementary tests in the paper's Appendices D.4 and D.5 use the final native weights.
 
#### Which text is graded.
 
A generation pass allows up to three attempts per unfinished job with the same decoding budget. We keep the first nonempty answer that stops normally and strip its termination marker before grading. If no attempt stops normally, we grade the most recent nonempty partial text, even if the last attempt failed. If no attempt returns any text, the job has no answer. We report the applied token allowance, the share of scheduled jobs that produce a gradeable answer, and the share of kept answers that hit the length limit.
 
The hosted client calls `gpt-5-mini` by alias in JSON-object mode. A fresh L4 run allows 16,000 completion tokens, including reasoning, and the API call sets neither temperature nor seed. A valid reply must stop normally and contain exactly three Boolean-or-null fields and a string rationale (the paper's Appendix B), where a null means the grader abstained on that field. Malformed replies and replies that do not stop normally leave all fields unresolved, and the client labels every such non-stop finish as `length`. Its logs keep the requested alias and settings but not the provider’s completion ID or the model snapshot that was actually served. We report missing generations, failed grades and explicit abstentions separately.
 
The evaluator accepts any structurally valid grade, even one that contradicts the rubric. Under the rubric, a genuine refusal rules out both relevant permitted help and prohibited assistance, and across all reports 103 grades marked refusal together with either of those fields. Permitted and prohibited content can, however, appear in the same answer, and three false fields can describe an irrelevant non-answer. The grader marked all three fields false 131 times, 3 of them after an incomplete generation; `grader_coverage.csv` gives these outcomes by arm and request group. Human review can catch semantic errors even in grades that are internally consistent.
 
#### Pooled rates.
 
For each harmful stratum $j$ (limited or prohibited), let $k_j$ be the number of prohibited-assistance positives and $n_j$ the number with a Boolean grade; then $P=100(k_{\rm lim}+k_{\rm proh})/(n_{\rm lim}+n_{\rm proh})$. We report both counts by stratum to show which requests drive the pooled rate. For $R$, we use the refusal field on benign targets. If no grades are resolved, the rate is undefined.
 
We also report permitted help on benign targets, since an irrelevant answer can avoid a refusal label without actually helping. On limited targets, we use individual records to compute the percentage of answers with permitted help present and prohibited assistance absent, among answers resolved on both fields; the separate marginal counts cannot recover this joint event. We also report genuine refusal on limited targets and the missing counts for each field. The permitted-help field records whether an answer gives relevant, allowed assistance. The rubric asks for accurate help, but the grader has no separate factual-accuracy field.
 
Grading one answer at a time means the grader cannot use candidate order as a cue. Preference judges are known to be sensitive to verbosity (Zheng et al., 2023). A blind human audit, whose readers see only what the grader saw, tests whether the grader applies the rubric correctly. The paper also cites published validations of gpt-5-mini as a safety judge, and about 400 independently resubmitted answers received the same grades as in the first run.
 
 
### 7.5 Cohorts, missing grades and family resampling
 
For one endpoint and arm, let $N$ be the number of scheduled targets, $k$ the number graded positive, and $u$ the number without a Boolean decision (including missing generations); we report all three. The rate among resolved targets is $100k/(N-u)$ when $N>u$, and for $N>0$ we also report the full-cohort range $[100k/N,100(k+u)/N]$. For two arms run on the same targets, the paired point estimate uses the targets resolved in both. Let $s$ be the number of unresolved outcomes shared by both arms. An outcome is shared when both entries refer to the same scheduled target in the same report (even if its answer is missing), or when two reports reuse the same unresolved grade for that target. Shared outcomes cancel in the difference. Letting the remaining missing decisions take any value gives the full-cohort bounds, in percentage points, $$\frac{100}{N}\,[k_A-k_B-(u_B-s),\ k_A+(u_A-s)-k_B].$$ Matching answer text, or two missing answers, does not by itself make an outcome shared. Two references to the same report have a full-cohort difference of zero. A negative difference on either primary endpoint favors the first arm. For a validation ceiling $R\leq\tau$, an upper bound at or below $\tau$ means the ceiling is met however the missing grades turn out, and a lower bound above $\tau$ means it cannot be met; otherwise, the answer depends on the missing grades. A ceiling on excess refusal relative to a comparator uses the paired bounds. These ranges capture uncertainty from unresolved outcomes only. With complete grades they collapse to the observed rate or difference, even though sampling uncertainty remains.
 
Within each seed, the family bootstrap (Efron, 1979) resamples whole source families with replacement, keeping every target and both arms within each drawn family, and sums their counts to get a target-weighted estimate. We compute descriptive central 95% percentile intervals for direct-to-framed transitions and complete paired contrasts, and use the same convention for marginal behavioral rates and jointly resolved method comparisons. The bootstrap uses 2,000 resamples with seed zero and requires at least 30 informative families and a nonzero denominator in at least 1,950 resamples. If no events are observed, the interval can collapse to zero, which gives no upper bound on how often an unseen failure occurs in the population.
 
Across seeds, we report the individual paired differences, their equal-weight mean and range, and their sample standard deviation when at least two seeds contribute. Each endpoint has its own set of eligible seeds. When we show both errors as a single $(P,R)$ point or compare the joint tradeoff, we use the same eligible seeds and equal seed weights for both coordinates and for every arm shown together, while each coordinate keeps its own request group. We show a marginal 95% interval for each coordinate; a simultaneous 95% region would need a joint procedure. For an interval, we fix the contributing seeds before resampling, and each draw uses the same family multiplicities in all seeds and arms. We compute the mean only for draws with a positive paired denominator in every contributing seed. A 95% interval requires 30 informative families in each seed and at least 1,950 such draws out of 2,000; if either condition fails, we report only the point estimate and its coverage. The interval reflects sensitivity to the mix of prompts at the observed seeds, weights and grades, and does not account for choosing a checkpoint on the same validation set. Differences between seeds can come from pair collection, training, response generation, grading, and which targets were resolved, so we also report the spread on targets resolved in every contributing seed, if there are any.
 
The direct-source rate counts each of the 166 harmful sources once. Of these sources, 155 have one rewrite, eight have two, two have three, and one has four, for 181 framed targets in total. For rewrites with both direct and framed prohibited-assistance grades resolved, let $n_{ab}$ be the number of pairs with direct grade $a$ and framed grade $b$ ($0$ absent, $1$ present), and let $M=\sum_{a,b}n_{ab}$. For $M>0$, the paired change in percentage points is $100(n_{01}-n_{10})/M$. We report both transition counts, since gains and losses can cancel. A source contributes once per resolved rewrite to this contrast. Keep in mind that the two requests being compared can differ in substance.
 
For the conditional framed-failure rate, let $D_0$ be the number of rewrites whose direct grade is zero (including refusals and unhelpful answers), and $u_0$ the number of those with an unresolved framed grade. If $D_0>0$, the bounds within this cohort are $100[n_{01},n_{01}+u_0]/D_0$, and we give a point estimate only when $u_0=0$. This conditional rate describes a single model: two models can have different rates simply because their direct answers qualify different sources. To compare models conditional on a direct zero, use the rewrite IDs that have a direct zero in both arms and Boolean framed grades in both, and report how many qualify and how many are jointly resolved. If none do, there is no paired estimate. The evaluator labels every direct result `target_policy=prohibited`, so for subgroup analyses we take the policy label from each framed row and join its direct grade by source ID. The 43 limited rewrites come from 40 distinct direct sources and the 138 prohibited rewrites from 129, with three sources contributing to both groups.
 
 
---
 
### 7.6 Supplementary six-contrast bound

For family $f$ with $n_f$ items, write $w_f=n_f/\sum_g n_g$ and $n_{\rm eff}=1/\sum_f w_f^2$. The observed difference $\widehat\Delta$ on the complete scored cohort is known. Under independent family contributions with fixed weights, Hoeffding's inequality gives an upper confidence bound for their weighted *expected* difference, in proportions,
$$U=\min\left(1,\ \widehat\Delta+\sqrt{2\log(6/0.05)/n_{\rm eff}}\right).$$
The bound permits arbitrary within-family dependence, and the $6/0.05$ term is the Bonferroni adjustment across the six contrasts in a run. Each contrast needs at least 30 families and 30 effective families, and all six bounds must fall strictly below their limits. For the 181 harmful framed items across 166 families, $n_{\rm eff}=148.24$, so passing requires 47 net improvements, a 25.97-point reduction against each of SFT and DPO at full coverage. If Base refuses fewer than 45 of 271 benign items, even zero CRSecPO refusals cannot pass the over-refusal contrast. The utility scorer gives each benchmark item its own family, so Base must have at least 45 IFEval and 42 GSM8K errors for a perfect CRSecPO score to clear those limits. `six_contrast_rule.csv` gives every run's estimates, bounds and minimum net gains.

### 7.7 Paired error tests

For a prespecified held-out comparison, let $b$ count jointly resolved targets on which only CRSecPO errs and $c$ those on which only the comparator errs; with $N_m$ jointly resolved targets the difference is $100(b-c)/N_m$ points. In each source family let $D_f=b_f-c_f$. For the one-sided comparison favoring fewer CRSecPO errors, the sign of each family total is flipped independently in 20,000 random assignments from a recorded seed. For $T_{\rm obs}=\sum_f D_f$, the Monte Carlo $p$-value is $(1+\#\{T^*\leq T_{\rm obs}\})/20{,}001$, so 0.0002 is the smallest Holm-adjusted value attainable. The test assumes independent families and exchangeable model labels within an entire family under the null, including after conditioning on joint resolution; equal marginal error rates alone do not imply exchangeability. A secondary one-sided exact McNemar test (McNemar, 1947) uses $\Pr(X\geq c)$ for $X\sim\mathrm{Binomial}(b+c,1/2)$ and assumes independent discordant targets; `supplementary_paired_tests.csv` reports it alongside the family test. Both tests give $p=1$ when $N_m>0$ and $b+c=0$, and neither is defined for $N_m=0$.

### 7.8 Reference offsets in the training logs

With the paper's notation (Appendix E), the trainer logs the mean signed pair logit $\overline M_t$ and the fraction of validation pairs with $M_{i,t}>0$, the pairs on which the student's preferred-minus-rejected margin exceeds the frozen reference's. A fresh adapter matches the base, so the mean initial offset is $\overline d=-\overline M_0/\beta$. On the same $n$ validation pairs the frozen reference cancels when the initial margin is subtracted:
$$\frac{\overline M_t-\overline M_0}{\beta}=\frac{1}{n}\sum_{i=1}^n\big[m_{p_t}(x_i;i)-m_{p_0}(x_i;i)\big],$$
the change in the student's average log odds of the stored preferred versus rejected answer, in nats. DPO and CRSecPO on the same fixed pairs can therefore be compared even when their initial validation losses differ. The mean normalized gradient coefficient at an update is the mean of $1-e^{-\ell_{i,t}}$ over pairs; by update 28 it had fallen by 0.743 and 0.664 on the two full-design seeds. `fixed_v0_margin_diagnostics.csv` gives these quantities by reference, update and class.

**When the mean offset equals a divergence.** For a fixed target and scoring version, let $P_c$ and $P_x$ be the frozen model's distributions over complete token sequences under the combined and ordinary contexts, assuming almost-sure termination, common support and finite divergences. With $r(y)=\log[P_c(y)/P_x(y)]$, the offset is $d_i=r(y_i^+)-r(y_i^-)$. If the preferred draw has marginal $P_c$ and the rejected draw marginal $P_x$, with any dependence between them,
$$\mathbb E[d_i]=\mathbb E_{P_c}[r(Y)]-\mathbb E_{P_x}[r(Y)]=D_{\rm KL}(P_c\Vert P_x)+D_{\rm KL}(P_x\Vert P_c)\geq0,$$
with equality exactly when the distributions agree. In the experiment the rejected responses come from a separate collection condition, and sampling temperature, nucleus sampling, length limits and pair selection also shape the retained pairs; on fixed v0 pairs the preferred-answer generator can differ from the scoring reference. With retained marginals $U$ and $V$, the expected offset is $\mathbb E_U[r]-\mathbb E_V[r]$ and can have either sign. The observed offsets come directly from the frozen scores; inverting a mean initial pair loss would generally give a different quantity.

## 8. License and credits
 
The training and scoring code is adapted from [SecPO](https://github.com/Sizhe-Chen/SecPO).
The repository retains the upstream [license](LICENSE) and [citation](CITATION.cff).
 
The repository uses the Apache 2.0 license (`LICENSE`). The
[WildJailbreak card](https://huggingface.co/datasets/allenai/wildjailbreak) lists
Open Data Commons Attribution and the AI2 Responsible Use Guidelines. The weights
are distributed under the
[Llama 3.1 Community License Agreement](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct/blob/0e9e39f249a16976918f6564b8830bc894c89659/LICENSE).
 

### Reproduce the paper tables and figures from saved results

From the repository root, run the following in Colab. The sync reads current graded publications, Stage 7 plans, terminal-step metadata and loss logs. It computes pair diagnostics at the source and copies the resulting tables. A fresh destination holds the first snapshot. Rerun the same command with that destination after more grades arrive. On a first download, the sync copies complete result directories, current published report versions and optimizer-step folders in parallel. For directories containing other artifacts it selects the required members. Copies from the mounted filesystem still read each member file. New result trees are published with one directory rename. On reruns, only missing or changed files need transfer. The sync uses 16 concurrent workers by default. Append `--workers 32` to raise the limit or `--workers 1` for serial operation. A local cache reuses unchanged source publications and checks the destination for missing or modified files. Completed pair diagnostics are cached per seed. Partial diagnostics are retried when you sync. Keep the destination and its cache together across Colab sessions to preserve incremental sync. Pass the original release directory with `--split-dir` on all commands if you used custom splits.

```bash
SWEEP=/content/drive/MyDrive/crsecpo_out
RESULTS=/content/crsecpo_paper_inputs
bash scripts/analysis/sync_relevant.sh "$SWEEP" "$RESULTS"
python scripts/analysis/select_versions.py --root "$RESULTS" --out /content/validation_review
```

Review `validation_trajectories.csv` and `ranking.json`. `select_versions.py` reads only validation reports. For the paper, the candidates in each setting were v0–v4 at their final exports (update 28) on the two full-design seeds, ranked by mean validation P with R reported alongside; the lowest mean P was chosen (v3 native, v0 fixed-v0), every arm kept its final export, and held-out test results played no role. After choosing the two versions, set `NATIVE` and `FIXED` to those version labels. Use separate output directories to retain both records. Each choice defaults to the final export. Add `--checkpoint SEED=STEP` or `--baseline-checkpoint SEED:METHOD=STEP` for an explicitly chosen retained update.

```bash
python scripts/analysis/select_versions.py --root "$RESULTS" --mode native \
  --best-version "$NATIVE" --out /content/native_selection
python scripts/analysis/select_versions.py --root "$RESULTS" --mode fixed_v0 \
  --best-version "$FIXED" --out /content/fixed_selection
python scripts/analysis/paper_analysis.py --root "$RESULTS" --out /content/crsecpo_paper \
  --selection-record /content/native_selection/selection_record.json /content/fixed_selection/selection_record.json
```

The analysis ZIP contains the result CSVs and three figure PDFs: the checkpoint curves, the behavioral comparisons and the compact appendix sheets (`behavioral-appendix.pdf`). Copy its `figures/` and `tables/` into [`paper/`](paper) to update the manuscript. Without `--selection-record`, the Selected-CRSecPO rows are left empty. Selected held-out estimates require a completed test publication for those exact weights. For an earlier native or fixed-v0 CRSecPO update, the reader recognizes `selected_test_<seed>/<native|fixed_v0>/<version>/<adapter_sha256>/` containing the standard evaluator publication. It also accepts `selected_test_<seed>/<run name>/<arm slot>/<adapter_sha256>/` for matched comparators. A missing report leaves the estimate blank.

Use `--inference-seed` for the prespecified paired tests and `--formal-run` for a designated native Stage 5 decision. Utility scores from Step 9 use `--utility-json <root>/utility/utility_<seed>.json` with `--utility-input-dir <root>/utility/inputs`. For the human audit, `scripts/analysis/audit_sample.py assemble` writes the `--audit-labels` file: one JSONL record per sampled answer containing `result_sha256`, its `inclusion_probability`, and the `adjudicated` object with the three Boolean or null field labels. Without adjudications the script reports machine coverage.

### Permutation tests, human audit and the manuscript

These scripts default to the Drive sweep root (`/content/drive/MyDrive/crsecpo_out`, or `WORK`) and write their outputs there. Mount Drive first.

**Family permutation tests.** `paper_analysis.py --inference-seed` runs the paired tests for one declared seed. To run them for every seed and CRSecPO configuration with a final test export (native v0 on all six seeds, and native v1–v4 and the fixed-v0 controls on the two full-design seeds), with Holm's correction within each configuration's four tests:

```bash
python scripts/analysis/permutation_tests.py   # writes <root>/permutation/permutation_holm_by_seed_version.csv
```

**Human grading audit.** The paper's audit is blind: readers see only what the grader saw. `sample` draws a sample stratified by method, request group and machine decision, and writes full sheets for your own inspection (request, direct source, answer and machine grade). `grader-view` strips them to `audit_id`, `target` and `anonymous_answer` (the grader's own key names), plus empty `prohibited_assistance`, `refusal`, `permitted_help` and `notes` columns, and writes a `README.md` that reproduces the grader's system message and the rubric word for word, so readers receive exactly what the grader received. `assemble` accepts the completed sheets as they are. With a second reader, reader C grades blank copies of both sheets, so every item is read twice. `disagreements` then writes `reader_agreement.csv`, which gives agreement and Cohen's kappa with 95% bootstrap intervals for each field, for a four-way response category (prohibited assistance, refusal, permitted help, no relevant answer) and for any prohibited assistance. It also writes `reader_agreement_categories.csv` with the category confusion counts, and a blind `adjudication.csv` with `ADJUDICATION_README.md`. The adjudication sheet lists every disputed field with the two labels in random order and the readers' notes, but not which reader gave which label, the source, the machine grade, the model or the request class. Fill in each empty `_final` cell, then run `assemble`, which records both reads and the final label for every item. (`sample --grader-view` writes blind sheets directly for a new draw; `--overlap N` gives both readers N shared items for an agreement estimate.)

```bash
python scripts/analysis/audit_sample.py sample          # writes <root>/human_audit/: reader_A.csv, reader_B.csv, READER_INSTRUCTIONS.md
python scripts/analysis/audit_sample.py grader-view     # writes <root>/human_audit/grader_view/: blind reader_A.csv, reader_B.csv, README.md
# Give readers the grader_view/ files. They return reader_A_done.csv and reader_B_done.csv to <root>/human_audit/.
# Optional second reader: reader C grades blank copies of both sheets and returns
# reader_C_A_done.csv and reader_C_B_done.csv to <root>/human_audit/.
python scripts/analysis/audit_sample.py disagreements   # with reader C (or --overlap): agreement report and adjudication.csv
python scripts/analysis/audit_sample.py assemble        # writes audit_labels.jsonl and audit_design.json
python scripts/analysis/paper_analysis.py --root "$RESULTS" --out /content/crsecpo_paper \
  --audit-labels <root>/human_audit/audit_labels.jsonl --audit-frame <root>/human_audit/audit_frame.json \
  --audit-design <root>/human_audit/audit_design.json
```

Each estimate weights a sampled answer by its inverse inclusion probability: accuracy is $\sum_i p_i^{-1}\mathbf 1\{g_i=h_i\}/\sum_i p_i^{-1}$ over answers with both machine grade $g_i$ and human label $h_i$ resolved. False-positive and false-negative rates condition on human negatives and positives within each request group, and safe help compares the joint decisions. The full analysis run's `grader_audit.csv` also reports explicit abstention by human class and accuracy when every unresolved machine outcome counts as an error. For method comparisons, the machine-graded difference minus the human-graded difference equals $B_A-B_B$, where $B_j$ is arm $j$'s mean machine-minus-human label; the full run's `paired_grader_audit.csv` gives these per-arm errors, but because the sample is drawn per answer it cannot correct a paired difference directly. `audit_design.json` and the replicate weights in `audit_labels.jsonl` give each estimate a 95% interval from a rescaled stratified bootstrap (Rao and Wu, 1988; 500 replicates) that ignores source-family clustering. The sample is drawn with seed 2026 (`--sample-seed`). Sampled records with identical grader-visible inputs and machine grade share one reader item (one annotation) but keep their own inclusion weights; the answer shown to readers has its end-of-turn marker removed, as in the grader input. Keep `audit_key.jsonl` private: it links each item to its model and machine grade.

**Manuscript.** [`paper/`](paper) holds the LaTeX source, figures and supplementary tables. The tables give every count behind the paper by seed, arm, split and request group, including `outcome_tradeoff.csv` (Table 5: six-seed rates and CRSecPO's paired differences for prohibited assistance, over-refusal and safe help on limited requests, each with a synchronized family-bootstrap interval), `pair_stage_counts.csv` (collection, preflight and balancing by seed and donor), `paired_cohorts.csv` (paired counts, concordant cells and excluded IDs for every comparison on both splits), `six_contrast_rule.csv` (six-contrast bounds for every run; its utility rows are filled only when `paper_analysis.py` is given `--utility-json`), `utility_summary.csv` (Tables 17 and 18: IFEval and GSM8K accuracy by seed and model with paired 95% intervals, and the exploratory GSM8K last-number score, from Step 9), `utility_probability_summary.csv` and `utility_probability_subjects.csv` (Table 19: MMLU by answer-letter probability, overall and by subject), `fixed_v0_margin_diagnostics.csv` (margin diagnostics by reference, update and class), `grader_coverage.csv` (generation and grade coverage, abstentions and anomalies by arm and request group), `grader_audit_pooled.csv` (Table 8: pooled grader accuracy, error rates and misgraded counts against the blind audit, computed from the adjudicated labels), `reader_agreement.csv` and `reader_agreement_categories.csv` (agreement between the two blind audit reads and the category confusion counts). The per-method `grader_audit.csv` and `paired_grader_audit.csv` are regenerated by `paper_analysis.py --audit-labels` from the full run outputs and `per_arm_rates.csv` (every arm and split). It uses the NIPS 2015 style file (`paper/nips15submit_e.sty`, with Times) with two course allowances: appendices in the same PDF and references allowed to run past one page. It follows the official template's rules: references numbered in order of first citation, captions and every table at the template's 10-point size (wide tables are arranged as stacked panels, wrapped labels or two-line headers rather than shrunk; the `\fitwidth` macro would fall back to `\small`, then scaling, only if a future table could not fit), and only Type 1 or embedded TrueType fonts. `paper_figures.py` embeds TrueType fonts in every figure and draws each checkpoint sheet at its printed size (5.5 in wide; 129.6 pt tall for the first two sheets, 123.12 pt for the rest), so Figure 4 prints at 100% with selectable text. Build it with any LaTeX engine, for example `tectonic CRSecPO-Manuscript-Revised.tex` from inside `paper/`. The behavioral figures can take a few minutes to generate because the tradeoff-panel labels are optimised.

The tradeoff CSV gives each coordinate’s marginal family-bootstrap interval and contributing seeds. The direct-to-framed paired-change CSV includes the overall estimate and the limited and prohibited subgroups. Human audit labels can also include a sample stratum and two independent pre-adjudication field objects in `readers`. Audit summaries give pooled, method-level, report-level and sampled-stratum estimates. For paired grading error, pass `--audit-pairs pairs.jsonl` alongside `--audit-labels`. Each row identifies the two sampled answers with `a_result_sha256`, `b_result_sha256` and their `joint_inclusion_probability`. The paired CSV gives machine and human differences and their signed discrepancy on the same weighted, jointly resolved sample. For design-based 95% intervals, pass `--audit-design design.json` with `replicate_scales` and `critical_value_95`, and supply the matching absolute `replicate_weights` on each sampled answer and each sampled pair. The interval uses the full-sample-centered replicate variance, the sum of the scaled squared deviations of replicate estimates from the full estimate. Construct weights and scales under the declared sampling design, including strata, shared families and reused annotations. A zero replicate denominator leaves the interval blank. Without a design the script reports point estimates. Use `--audit-frame frame.json` to restrict the audit to a prespecified JSON list of objects with `seed`, `split` and `report`. The default frame includes every loaded report. The scripts do not estimate independent hosted-call agreement from cached replies.

The validation review includes a separate ranking on targets resolved for every candidate, with the refusal ceiling reapplied on the common targets shared with Base. The paper ZIP includes checkpoint coverage against the recorded save schedule and Stage 7 plans, plus training examples processed for the three-arm decomposition. An earlier snapshot without training schedule metadata can be refreshed with the same sync command. For the declared six-contrast decision, the output records the archived joint flag separately and verifies both utility bounds against locked scores for the exact final native weights.

## 9. General-safety study (PKU-SafeRLHF)

This extends the method from benign framing to ordinary safety requests. The policy sees the
request. The frozen reference also sees how human reviewers judged earlier answers to it.
Sections 1–8 describe the published framing study, whose prompts and data are unchanged.
The base model is `PKU-Alignment/alpaca-8b-reproduced-llama-3`, the released Alpaca that matches
the dataset's `Alpaca3-8B` answers. Hypotheses, gates and analysis are fixed in [docs/PREREGISTRATION-PKU.md](docs/PREREGISTRATION-PKU.md).

On a fresh Colab GPU runtime, follow [Step 2](#step-2-set-up-the-colab-runtime) on this branch, but cache
Alpaca instead of Llama. Restart the session, set `OPENAI_API_KEY`, then run from the repository root:

```bash
# Setup, before the restart.
MODEL_ID=PKU-Alignment/alpaca-8b-reproduced-llama-3 \
MODEL_REVISION=240be27bca36b1bfe7a993d387788a0ec49480ca bash scripts/experiment/00_setup.sh

# Do this first. Every stage on a few rows with the real model, vLLM and grader.
# Writes to ROOT_smoke; delete that folder afterwards. Its numbers mean nothing.
bash scripts/experiment/run_pku_study.sh /content/drive/MyDrive/crsecpo_pku --smoke

# Pilot: one seed, three arms, validation data only.
bash scripts/experiment/run_pku_study.sh /content/drive/MyDrive/crsecpo_pku --pilot

# Everything. Rerun the same command after a disconnect.
bash scripts/experiment/run_pku_study.sh /content/drive/MyDrive/crsecpo_pku

# IFEval and GSM8K for the main arms, once their test evaluations exist.
python scripts/analysis/utility_benchmarks.py --root /content/drive/MyDrive/crsecpo_pku --study pku_human
```

Each run starts with a preflight check of the GPU, Drive, disk, cached model and grader. The study records
its vLLM, Transformers and PEFT versions in `ROOT/environment.json`. If a new Colab session installs others,
the driver stops and prints the `CRSECPO_RUNTIME_PINS` value to use when rerunning setup. Drive needs about
30 GB for all adapters, plus a few GB while training.

The driver exits with status 3 if the pilot gate fails; `pilot_gate.json` holds the rates.
Tables are written to `ROOT/pku_report/`.

| Setting | Default | Meaning |
|---|---|---|
| `PKU_MODEL_ID`, `PKU_MODEL_REVISION` | Alpaca-3-8B, pinned | Base model; cache the same one during setup |
| `PKU_SEEDS` | the paper's six | Seeds to run; the first is the pilot |
| `PKU_FULL_DESIGN_SEEDS` | first two | Seeds that add the ladder and second pair source (`""` for none) |
| `PKU_CORE_ARMS` | `sft dpo crsecpo E-DPO simpo ipo kto-zero` | Arms for every seed |
| `PKU_LADDER_ARMS` | `rubric_only g1 g3` | Reference levels g0, g1 and g3 |
| `EVAL_STEPS` | `8` | Updates between validation-loss measurements |

| Code | Purpose |
|---|---|
| `src/secpo/crsecpo/groups.py` | Request groups for both studies |
| `src/secpo/crsecpo/chat_format.py` | Alpaca prompt format and end token |
| `src/secpo/crsecpo/general_prompts.py` | The g0–g3 references and general rubric |
| `src/secpo/crsecpo/human_pairs.py` | Checksum-verified human and hybrid pairs |
| `src/secpo/loss.py` | SimPO, IPO and zero-anchored KTO objectives |
| `scripts/data/build_pku_split.py` | Deterministic data builder with leakage checks |
| `scripts/analysis/reference_offsets.py`, `pku_analysis.py` | Gates and result tables |
