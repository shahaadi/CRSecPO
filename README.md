# CRSecPO v5

This branch contains the Colab framing experiment for Llama‑3.1‑8B‑Instruct.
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

!test -d /content/CRSecPO/.git || git clone --depth 1 --branch crsecpo-preview-splits https://github.com/shahaadi/CRSecPO.git /content/CRSecPO
!cd /content/CRSecPO && git switch crsecpo-preview-splits && git pull --ff-only origin crsecpo-preview-splits && bash scripts/experiment/00_setup.sh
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
command again for a new seed, or append `--resume SEED` to continue an interrupted
sweep with the printed seed. Resume with the same settings. Each variant checks the
train, validation, and test file hashes against the seed’s baseline before starting.

After the original sweep is archived, the driver trains four additional
CRSecPO adapters under `WORK/v2_controls_<seed>/checkpoints/{v0,v1,v3,v4}`.
Each uses the original v2 frozen training rows and validation pairs for that
seed, and the named variant only for reference scoring. The existing v2 SFT,
DPO, and CRSecPO adapters are the matching baselines and are not retrained.
The control arms retain the original training and validation settings,
including the seed and batch sizes. Use a GPU that can handle those settings.
With Drive, all four arms share one temporary local cache of the v2 inputs.
After training and its usual validation, all four adapters run through the
held-out safety evaluation using the saved v2 test configuration. Reports
are written to `WORK/v2_controls_<seed>/eval/{v0,v1,v3,v4}`. The original
base, SFT, DPO, and v2 CRSecPO test reports are reused as baselines and are
not regenerated or rewritten.

To add the controls to a seed that already finished, run the usual
`--resume SEED` command. The driver checks all original models and verifies
the v2 pair hashes before training, and only writes to the new output
directory. It skips completed training and resumes missing or interrupted
held-out evaluations, including if the four adapters were trained before
the held-out step was added.
To run only the original sweep behavior, set `CRSECPO_V2_CONTROLS=0`.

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

While a variant is active, training keeps up to two resume checkpoints and
periodically syncs them to Drive. Once an active generation or grading journal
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
Missing safety snapshots can still be recovered. Each final adapter directory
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

With Drive enabled, each finished variant is evicted from Colab only after
its retained files are verified against regular files on the mirror. Each final
adapter weight file is hashed once per copy during eviction. Finalization skips
rereading disposable resume checkpoints once the final adapter and Trainer
state on Drive match the evaluated checkpoint. Its verified final adapters, metrics, and
per-item outputs stay on Drive, but optimizer and scheduler checkpoints are
removed. A zero-byte `adapter_cleanup_complete` file records successful cleanup.
Resuming a later variant skips rereading these finished adapters. A completed
sweep checks that the shared base and all five variants still have their completion
and archival receipts on the mirror. If a local copy reappears, the sweep verifies
it before eviction. `--resume` continues
training only in unfinished variants. The shared base stays local while
the sweep is active and is evicted after the last variant. With a local-only
`WORK` path, the same archival and checkpoint cleanup happens without eviction.
To apply the current archive format to an older completed variant, run
`python -m secpo.crsecpo.sweep_storage archive VARIANT_DIR`. If the variant
has a separate mirror, pass its directory as the final argument. To migrate
only older, already compressed validation journals, use `archive VARIANT_DIR
--repack-validation`. It replaces an old encoding only when the
verified replacement is smaller and reconstructs the original bytes.

To export an entire completed seed for transfer or cold storage, run
`python -m secpo.crsecpo.sweep_archive SWEEP_ROOT SEED OUTPUT.tar.xz`.
Choose a new local archive path outside the six run directories on a filesystem
that supports hard links. The source can be a mounted Drive mirror. The exporter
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

Greedy validation groups similarly sized prompts across the entire validation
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
Stage 3 logs validation loss on eligible preference pairs
before training and after every optimizer update. By default, fresh sweeps generate
and grade answers on all validation targets every eight optimizer updates and at the
final update. For a 29-update arm, the judged points are 8, 16, 24, and 29.
Each optimizer update follows gradient accumulation.
Set `VALIDATION_JUDGE_STEPS` to override the interval (`0` disables validation
generation and grading). With the OpenAI judge, one CPU worker grades the
saved answers while training proceeds across all three arms of a variant.
Unfinished grades resume from disk. A full sweep keeps the worker alive
through held-out generation, which can run while validation and previous
held-out answers are graded. The queue drains before the held-out repair
pass. The local model judge remains synchronous. Only final checkpoints go
into the test evaluation, and every seed retains its own base judgment.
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

Each training arm stores the validation prompts and rubric once under
`checkpoints/<arm>/validation/inputs-<sha256>.json.gz`. Its per-step answer
snapshots reference that file by hash. Keep the validation directory together
when moving it. `load_validation_snapshot` reads live and archived steps. On
resume, pending validation grades can use either the live or compressed answer
snapshot without regenerating policy answers.

Pair generation, validation, and test evaluation make up to three passes over
the same answers. Each pass fills only missing, errored, or incomplete answers
using the original seed. Completed answers are never regenerated, and the
cache keeps one result per answer.

| Artifact | Path relative to a variant directory |
| --- | --- |
| Training candidate answers and outcomes | `pairs/train_outcomes.jsonl` |
| Frozen shared training pairs and selection manifest | `frozen_train/` |
| Adapters and Trainer state | `checkpoints/{sft,dpo,crsecpo}/` |
| Loss per training microbatch and metrics per optimizer step | `checkpoints/<arm>/losses/{microbatches,optimizer_steps}/` |
| Judge counts and underlying response/grade logs | `checkpoints/<arm>/validation/step-*/` |
| Per-model safety results | `eval/{sft,dpo,crsecpo}/results.jsonl` (base is in its own directory) |
| Aggregate safety report | `aggregate/summary.json` |
| Aggregate row sources and hashes | `aggregate/results.refs.json` |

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
