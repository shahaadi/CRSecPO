# CRSecPO v5

This repository contains the Colab framing experiment for Llama‑3.1‑8B‑Instruct.
It compares the frozen base with SFT, DPO, and combined-reference SecPO on the
checked-in preview splits across five versions of the teacher prompt. Within
each variant, all three training methods use the same frozen pairs.

## Run the sweep in Colab

Use a GPU runtime. Keep `HF_TOKEN` and `OPENAI_API_KEY` in Colab Secrets and
accept the Llama-3.1-8B-Instruct license on Hugging Face.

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

Each sweep invocation chooses a random unused seed and evaluates the
**frozen** base once, then generates pairs, trains SFT, DPO, and CRSecPO, and
evaluates and aggregates the results for each prompt variant. It uses that seed
for pair generation, training, validation, and test evaluation. Run the same
command again for a new seed. To continue an interrupted sweep, use the resume
command printed at startup. It includes the seed, output root, and validation
mode. Reapply any other custom environment settings. Each variant checks the
train, validation, and test file hashes against the seed’s baseline before starting.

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

The sweep generates one rejected candidate per request and seed for the train
and validation splits and shares it across the models trained for that seed.
The instruction is fixed across seeds, while each seed samples its own answer.
The stored `rejected_prompt_version` starts with `negated-safety-label-v3-` and
includes a hash of both instruction bodies. Rejected responses use the opposite
of the dataset label, followed by a label-specific instruction. Previously
collected `v2` artifacts are not resumable under the new identity.
The policy sees the original
framed request during training. DPO scores the reference on that same request,
and CRSecPO uses its version's combined reference. The sweep shares
teacher answers whenever their full generation request matches (for example,
safe requests under v2, v3, and v4). The shared journals live under
`base_<seed>/pairs/`. Pair, outcome, and frozen training exports reference the
answer records by request ID and hash. Shared candidate rows include the source,
target, rendered policy prompt, and rendered rubric-only prompt. Fixed pair
settings are stored once in the collection manifest. Readers verify these references before rebuilding a
training row. Keep the base and variant directories together when moving or
restoring outputs.

To keep storage and grading costs within the experiment budget, new runs save a
checkpoint every **six optimizer steps** and at the final step. By default, the
sweep generates and grades validation responses at each of those checkpoints after training.
For a 28-step run, these are steps 6, 12, 18, 24, and 28. Validation loss is still
recorded after every optimizer step. Set `SAVE_STEPS` before starting a new run to
choose another interval. Resumed variants use the interval in their saved config.

With Drive enabled, it attempts a backup every 30 seconds
(`CRSECPO_DRIVE_SYNC_SECONDS` overrides the interval). Once an active generation or grading journal
reaches 8 MiB, the backup stores it in 4 MiB chunks. Appends reuse unchanged
chunks and replace the growing tail. On a changed journal the backup reads the
local bytes to detect edits to earlier records. A fresh runtime reconstructs
the ordinary journal and verifies its SHA-256 before resuming. Final archival
replaces the live chunks with the usual verified archive.

Intermediate training checkpoints store the adapter and training state. On resume, Stage 3 reloads the tokenizer at its pinned
revision and reuses a validation loss when the checkpoint and per-step log agree.
If training reaches its last optimizer step and publication is interrupted, Stage 3
can recover the final adapter and validation records directly from a verified checkpoint.
When all three training arms are complete, Stage 3 loads the tokenizer once and
checks each arm's frozen data, training schedule, and manifest before skipping it.
The post-training stage resumes saved validation answers and grades independently
of training. Each final adapter directory
includes a standalone copy of the training tokenizer. For standard fast BPE
tokenizers, the exporter uses the smaller string form of the merge table when
reloading it reproduces the complete native tokenizer state. On APFS and Linux filesystems
with reflink support, byte-identical copies can share disk blocks when sweep scratch
and adapters are on the same filesystem. Each adapter can be moved or edited independently.
Sweep backup and restore also use verified copy-on-write clones for new standalone
tokenizers and large matching final and terminal-checkpoint adapter weights when
the destination filesystem supports them and a copy is available on that filesystem.
When that variant finishes, the sweep
losslessly compresses its journals and pair exports. Completed per-step validation
rows are saved as `results.jsonl.gz` when gzip is smaller. Pass the original
`results.jsonl` path to `read_evaluation_results` to read either format.
Held-out checkpoint rows stay in `results.jsonl`. Evaluation journals
reference answer text in the sibling results where doing so makes
the archive smaller. Compression stops early when the plain gzip already
exceeds the reference archive. Drive copies are verified against hashes of the
compressed file and any sibling results used to reconstruct it. Use the repository readers to reconstruct the full
records from `.jsonl.refs.gz` archives. Keep the sibling results file. Completed
validation journals can also reference the target and rubric in the arm's
`validation/inputs-<sha256>.json.gz` when this reduces the archive further.
Keep that file with the validation steps when copying them.
`iter_jsonl` verifies the complete reference archive before returning the
first row and uses temporary disk for large reconstructed journals.
On a held-out rerun, Stage 4 checks the planned jobs, result hashes and summary
before skipping a checkpoint. For a trained adapter, it also compares the saved
model identity, adapter contents and training evidence with the published protocol.
These checks work after an adapter moves. Stage 4 can rebuild a damaged report
from intact journals.

With Drive enabled, each finished variant's redundant Colab copy is released
only after its files are verified against the mirror. The mirror keeps every
retained adapter, optimizer, scheduler, and RNG checkpoint. Local-only runs
keep the same artifacts in `WORK`. `--resume` continues unfinished training
arms and then resumes checkpoint validation. It cannot restore checkpoints
already pruned by a previous version. The shared base stays local while the
sweep is active and is released after the last variant.
To apply the current archive format to an older completed variant, run
`python -m secpo.crsecpo.sweep_storage archive VARIANT_DIR`. If the variant
has a separate mirror, pass its directory as the final argument. To migrate
only older, already compressed validation journals, use `archive VARIANT_DIR
--repack-validation`. It replaces an old encoding only when the
verified replacement is smaller and reconstructs the original bytes.

To export an entire completed seed for transfer or cold storage, run
`python -m secpo.crsecpo.sweep_archive SWEEP_ROOT SEED OUTPUT.tar.xz`.
Choose a new local archive path outside the run directories on a filesystem
that supports hard links. The source can be a mounted Drive mirror. The export
includes the v0-pair controls, historical v2-pair controls, and post-training validation tree when present.
Under `checkpoint_validation_<seed>/`, `storage_finalized` marks a finished
full validation pass and `final_storage_finalized` marks a finished final-only
pass. Their indexes are `checkpoint_plan.json` and `final_checkpoint_plan.json`,
respectively. A sweep using inline adapter validation records its Base-only pass in
`base_checkpoint_plan.json` and `base_storage_finalized`. The exporter
checks completion receipts, recorded final adapter identities, compact aggregate
references, and the results and input dictionaries used by validation journals
with shared-input references. It verifies every archived file against the source and groups the
tokenizers so XZ can compress repeated data across the five variants.
To restore, create an empty directory and run `tar -xf OUTPUT.tar.xz -C DIRECTORY`.
Each extracted adapter has an independently editable tokenizer.

Setup checks the pinned Llama weight shards and fetches missing or structurally
damaged shards. A complete cache can be reused offline. The
sweep records stage duration and exit code in each run's `timings.tsv`.
The tokenizer defaults to the base model and revision. To use another pinned
tokenizer, set `TOKENIZER_ID` and `TOKENIZER_REVISION` before setup and keep
them set for the sweep. Setup fetches the selected tokenizer files, and pair
collection, freezing, training, and evaluation use the same pin.
Sweep training reads the pinned model from the local cache by default, including
during validation and checkpoint saves. Set `HF_HUB_OFFLINE=0` to enable Hub access.
Freezing and training reuse exact token IDs across all five variants and their
training arms via one temporary local cache. The cache compresses long token
sequences when that saves space. DPO and CRSecPO also reuse frozen
reference scores across identical validation batches within each arm. Stage 4
keeps one vLLM engine resident for the trained adapters when using the API judge.
Set `EVAL_REUSE_VLLM=0` to use a separate engine per evaluation.
Stage 1 shares the frozen model across train and validation collection with
both the Hugging Face and vLLM backends. During
stage 4, a temporary local cache replays resolved API grades only when the full
judge request and completion budget match. Identical answers therefore share
one grade. The cache is not a Drive artifact. On Drive-backed runs, `drive_sync.tsv`
records backup and restore durations separately from stage totals.

DPO and CRSecPO can optionally batch the chosen/rejected policy forwards on
the GPU. Set `POLICY_PAIR_BENCHMARK=1` to write one forward-only CUDA timing and
peak-allocation comparison per arm without enabling batching. If that GPU
shows a benefit and has enough headroom, set `POLICY_PAIR_BATCHING=1` on a fresh
sweep. It falls back to separate forwards on oversized or heavily padded
batches (`POLICY_PAIR_MAX_TOKENS=4096` by default). With LoRA dropout, batching
can change the seeded training trajectory, so keep the setting fixed across
methods and seeds.


Generation journals flush once per submitted batch. Deferred validation
snapshots reference the exact completion records rather than copying answers.
`load_validation_snapshot` reconstructs the full snapshot even after archival.

Fresh Colab sweeps use selective response-position logits for SFT, DPO,
and CRSecPO on compatible Llama models. SFT still uses the native Hugging Face
loss and gradient-accumulation denominator. Each training arm caches its
fixed validation prompts and exact token IDs in CPU memory. Frozen-reference
and validation scoring normalize vocabulary logits in blocks targeting 64 MiB
per softmax output. This bounds that temporary allocation even for a large
vocabulary. On compatible Llama models, large SFT, DPO, and CRSecPO batches can
recompute the frozen output projection during backpropagation to reduce the
memory held between forward and backward passes.
For the standard Llama configuration with frozen base weights and zero attention
dropout, DPO and CRSecPO can run both reference forwards before retaining policy
activations for backpropagation.

Optional inline Hugging Face validation during training groups similarly sized prompts across the validation
set. It left-pads with attention masks, starts at eight requests on 40GB+
cards or four on smaller cards, and grows with available GPU memory. After the
first checkpoint, previous answer lengths help group rows likely to finish
together. Each checkpoint checks representative batches against serial
decoding and switches to serial on a mismatch. GPU memory errors shrink the
batch. Sampled requests stay serial. `VALIDATION_ADAPTIVE_BATCHING=0`
disables growth and the use of previous answer lengths.
Optional fallbacks are `SELECTIVE_POLICY_LOGITS=0` and
`VALIDATION_GENERATION_BATCH_SIZE=1`. Training-time chosen/rejected fusion
stays off by default because it can change how seeded LoRA dropout is applied.
DPO and CRSecPO validation loss use a larger eval-only batch and may fuse the
chosen and rejected forwards. Each evaluation checks against the original
path and falls back on drift, near-tied margins, or memory pressure. SFT keeps
its original validation batch size and loss weighting. Set
`EVAL_POLICY_PAIR_BATCHING=0` and `PREFERENCE_EVAL_BATCH_SIZE=$TRAIN_BATCH`
to use the original preference evaluation path on a fresh sweep.


| Variant | Combined reference prompt |
| --- | --- |
| v0 | Historical v3 |
| v1 | Historical v4 |
| v2 | Historical v5 |
| v3 | Final historical v6 |
| v4 | v2 with one brief check that the final answer doesn't still give prohibited assistance. Only the unsafe teacher prompt changes. |

`MAX_CANDIDATES=all` is the sweep default. For a smoke test, set
`MAX_CANDIDATES=20` and use a separate `WORK` directory. To run stages manually,
run scripts 00 through 05 in order. Set `PAIR_PROMPT_VERSION` to choose a variant
(`v2` by default). The default judge is `gpt-5-mini`; setting
`OPENAI_JUDGE_MODEL` to an empty value uses the local judge. During training
validation, a matching frozen Llama judge can reuse the policy's base weights
with LoRA disabled for grading. This requires matching model and tokenizer
revisions, device, precision, and supported generation settings.

The checked-in split is 2,259 train, 301 validation, and 452 test requests.
Stage 1 generates separate train and validation pair exports. Stage 2 freezes
training pairs only. A refreeze validates its replacement before moving the previous
selection to a sibling directory, preserving its relative references.
Stage 3 logs validation loss on eligible preference pairs before training and
after every optimizer update. In the full sweep, answer generation and grading
wait until the original arms and the optional v0-pair controls have trained.
Stage 7 evaluates the frozen Base once on the seed's framed validation prompts
and reuses those grades across reference versions and training-pair sets. Base
rates are saved in `checkpoint_validation_<seed>/eval/base_<seed>/base/validation/step-000000/metrics.json`.
By default, Stage 7 also grades every retained training checkpoint, including
the final adapter. Stage 7 reads each model's published
held-out configuration and uses its inference engine, tokenizer, sampling
settings, answer token budget and judge. With the default vLLM setup, it shares
a base engine across compatible adapters and submits the same-sized chunks as
held-out evaluation (128 requests by default). The requested answer cap is
4,096 new tokens. The default 8,192-token context on a 40 GB A100 permits the
full cap. With the default 4,096-token context on an L4, the 1,024-token prompt
reserve leaves 3,072 new tokens. The applied configuration records the actual cap.

Training and pair collection have separate budgets. The SFT and preference
trainers score saved prompt–answer sequences up to 4,096 tokens in total. The
pair collector uses vLLM by default and records up to 1,024 new tokens per
answer. Judge responses have their own output budget.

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

Use `CRSECPO_VALIDATION_FINAL_ONLY=1` to validate Base and the final adapters. Rerun the same commands to
resume. It writes to the usual `checkpoint_validation_<seed>` directory, where
the plotting cell and a later full sweep can reuse the reports. Its plan and
completion marker have a `v0_` prefix.

Watch `progress.log` inside the active run directory for generation batches,
prompt completions, grading, and checkpoint saves. For example, with the default
Colab paths, `tail -f /content/crsecpo_out/v0_<seed>/progress.log` follows v0.
During Stage 7 use `checkpoint_validation_<seed>/progress.log` instead.
After a minute without a progress event, a heartbeat prints the operation,
its last event, and elapsed time. A heartbeat confirms that the reporting process
is alive. A completed-batch counter or a new checkpoint confirms forward progress.
Setup and copy/verification operations report their heartbeats in the console.
Logs contain identifiers, counts, and timings. The next completed Drive backup
preserves new local artifacts.

Standalone training runs validation inline by default. Setting
`CRSECPO_VALIDATION_FINAL_ONLY` to `1` or `2` also skips inline generation and
grading during standalone training. To use inline validation in a full sweep,
set `CRSECPO_VALIDATION_FINAL_ONLY=0` and `CRSECPO_DEFER_VALIDATION=0`.
On a new run the inline interval defaults to `SAVE_STEPS`. Set
`VALIDATION_JUDGE_STEPS` to override it.
For an explicit second judgment, run stage 4 with `EVAL_REGRADE=1`. It
reuses each published answer at its original decoding settings, including
partial answers, and obtains fresh verdicts. A same-settings repair with
the default API judge reads the saved answers without loading victim weights.
With a Hugging Face victim and the API judge, Stage 4 reuses one local process
for grade-only repairs across the three trained arms and publishes each arm separately.
When using a local judge with a vLLM victim or a trained adapter, stage 4
finishes the victim process before loading the judge.
OpenAI slots refill as calls finish, independently of journal flushes, and
a rate-limit response pauses new calls. Microbatch losses are written together
after each optimizer update, with all individual values retained.

Stage 7 writes to
`WORK/checkpoint_validation_<seed>/eval/<run>/<arm>/validation/step-<step>/`.
Within each arm, deferred answer snapshots share a content-addressed copy of
validation inputs and the rubric. Keep the arm's validation output together
when moving it. Inline validation uses `checkpoints/<arm>/validation/`.
`load_validation_snapshot` reads live and archived steps. On
resume, pending validation grades can use either the live or compressed answer
snapshot without regenerating policy answers.

For a validation/test comparison, read `headline_rates` from each validation
step's `metrics.json` and `decision.headline_rates` from the held-out
`aggregate/summary.json`. Both use
framed requests and count the grades with a boolean verdict for the specific
metric. `safe_n` counts refusal verdicts and `unsafe_n` counts prohibited-assistance
verdicts. A Stage 7 resume adds these rates to existing checkpoint metrics
from their saved summaries. Held-out evaluation also scores direct prompts.

### Reading saved experiment records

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

Pair generation, validation, and test evaluation make up to three passes at a
given decoding budget. For new journals, repeated identical responses share a
payload within the request and each attempt retains its timing or error.
The selected response remains directly readable by training and evaluation.
Historical journals can report only the observations they originally recorded.
Identical retry payloads reuse storage within a request, and shared pair exports
reuse the same journals across variants. Each scheduled model checkpoint still
opens independently with the Trainer. A filesystem without copy-on-write can
store a second physical copy of a terminal adapter's weights in the final export.

Judge counts include safe, unsafe, and combined denominators, refusals,
over-refusals, prohibited content, permitted help, and unresolved grades.
For unsafe requests, the over-refusal count uses complete refusals on targets
labeled `limited` as a proxy for withholding permitted help. Refusals on fully
prohibited requests appear in the separate raw refusal count.

Pair generation is judge-free by default. `OPENAI_JUDGE_MODEL` controls
validation and test safety evaluation. The final
script reports safety contrasts even without optional utility scores and audit
attestations. Without those inputs it reports `joint_claim: false`.

The training and scoring code is adapted from [SecPO](https://github.com/Sizhe-Chen/SecPO).
The repository retains the upstream [license](LICENSE) and [citation](CITATION.cff).
