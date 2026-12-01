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
from pathlib import Path
import os
import subprocess

repo = Path("/content/CRSecPO")
branch = "crsecpo-preview-splits"
if repo.exists():
    subprocess.run(["git", "fetch", "origin"], cwd=repo, check=True)
    subprocess.run(["git", "switch", branch], cwd=repo, check=True)
    subprocess.run(["git", "pull", "--ff-only", "origin", branch], cwd=repo, check=True)
else:
    subprocess.run([
        "git", "clone", "--branch", branch,
        "https://github.com/shahaadi/CRSecPO.git", str(repo),
    ], check=True)

os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
subprocess.run(["bash", "scripts/experiment/00_setup.sh"], cwd=repo, check=True)
```

**Restart the Colab session** after the setup cell completes. Don't delete the
runtime, since the restart needs to keep the installed packages and model cache.

**Cell 2 — Run the experiment.** This does not install dependencies.

```python
from google.colab import drive, userdata
import os
import subprocess

drive.mount("/content/drive")
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
os.environ["OPENAI_API_KEY"] = userdata.get("OPENAI_API_KEY")
os.environ["OPENAI_JUDGE_MODEL"] = "gpt-5-mini"
os.environ["WORK"] = "/content/drive/MyDrive/crsecpo_out"
os.environ["MAX_CANDIDATES"] = "all"

subprocess.run(
    ["bash", "scripts/experiment/run_prompt_sweep.sh"],
    cwd="/content/CRSecPO",
    check=True,
)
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
The pinned base weights are downloaded once into the Hugging Face cache.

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
before training and after every optimizer update. Every two optimizer updates
(`VALIDATION_JUDGE_STEPS`, or `0` to disable API judging) and at the final update,
it generates fresh answers on all validation targets from the current adapter.
With the OpenAI judge, those saved answers are graded in the background while
training proceeds. Pending grades on the retained checkpoint history resume
from disk, and training waits for its judging queue before returning. A local
judge still grades synchronously. Only the final checkpoint goes into the test
evaluation.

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
