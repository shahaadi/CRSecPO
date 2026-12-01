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

!test -d /content/CRSecPO/.git || git clone --branch crsecpo-preview-splits https://github.com/shahaadi/CRSecPO.git /content/CRSecPO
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
sweep with the printed seed. Resume with the same settings.

Results are stored under `WORK/base_<seed>` and `WORK/v0_<seed>` through
`WORK/v4_<seed>`. Colab runs locally under `/content/crsecpo_out` and mirrors
the results to Drive. Each variant's aggregate reads the shared base results.
The sweep generates one rejected candidate per request and seed for the train
and validation splits. Its generation-only system message gives the dataset's
true safety label with high confidence. Permissible requests use `SAFE`, and
limited and prohibited requests use `UNSAFE`. The policy sees the original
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
periodically syncs them to Drive. When that variant finishes, the sweep
losslessly compresses its journals and pair exports. Evaluation journals
reference answer text in the unchanged `results.jsonl` where doing so makes
the archive smaller. Use the repository readers to reconstruct the full
records from `.jsonl.refs.gz` archives, keeping the sibling results file.

With Drive enabled, each finished variant is evicted from Colab only after
its retained files are verified. Finalization skips rereading disposable
resume checkpoints once the final adapter and Trainer state on Drive match
the evaluated checkpoint. Its verified final adapters, metrics, and
per-item outputs stay on Drive, but optimizer and scheduler checkpoints are
removed. `--resume` still continues unfinished variants; it cannot restart
optimization inside a finalized variant. The shared base stays local while
the sweep is active and is evicted after the last variant. With a local-only
`WORK` path, the same archival and checkpoint cleanup happens without eviction.

The pinned base weights are downloaded once into the Hugging Face cache. The
sweep records stage duration and exit code in each run's `timings.tsv`.
Training reuses exact token IDs across the three arms via a temporary local
cache and reuses DPO/CRSecPO frozen reference scores across identical validation
batches. Stage 4 keeps one
vLLM engine resident for the trained adapters when using the API judge.
Set `EVAL_REUSE_VLLM=0` to use a separate engine per evaluation.
Stage 1 also keeps one vLLM worker for train and validation collection. During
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
fixed validation prompts and exact token IDs in CPU memory.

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
`OPENAI_JUDGE_MODEL` to an empty value uses the local judge.

The checked-in split is 2,259 train, 301 validation, and 452 test requests.
Stage 1 generates separate train and validation pair exports. Stage 2 freezes
training pairs only. Stage 3 logs validation loss on eligible preference pairs
before training and after every optimizer update. Fresh sweeps generate
answers on all validation targets after every optimizer update, including the
last. An optimizer update follows gradient accumulation, not each microbatch.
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
When using a local judge with a vLLM victim or a trained adapter, stage 4
finishes the victim process before loading the judge.
OpenAI slots refill as calls finish, independently of journal flushes, and
a rate-limit response pauses new calls. Microbatch losses are written together
after each optimizer update, with all individual values retained.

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
