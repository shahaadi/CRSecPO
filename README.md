# CRSecPO v5

This branch contains the Colab framing experiment for Llama‑3.1‑8B‑Instruct.
It compares the frozen base with SFT, DPO, and combined-reference SecPO on the
checked-in preview splits. Training uses the same frozen pairs across all three
arms. The prompt version is `crsecpo-target-rubric-v5`.

## Run in Colab

Use a GPU runtime. Mount Google Drive, then run this setup cell. Keep your
`HF_TOKEN` and `OPENAI_API_KEY` in Colab Secrets. The Hugging Face account must
have access to Llama‑3.1‑8B‑Instruct.

```python
from google.colab import drive, userdata
import os

drive.mount('/content/drive')
%env WORK=/content/drive/MyDrive/crsecpo_75_10_15
!git clone --branch crsecpo-preview-splits https://github.com/shahaadi/CRSecPO.git /content/CRSecPO
os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')
!cd /content/CRSecPO/scripts/experiment && bash 00_setup.sh
!pip uninstall -y torchao
os.environ['OPENAI_API_KEY'] = userdata.get('OPENAI_API_KEY')
```

Run the experiment in order. Use `MAX_CANDIDATES=20` for a smoke test in a
separate work directory. `MAX_CANDIDATES=all` uses all eligible candidates.

```python
%env MAX_CANDIDATES=all
!cd /content/CRSecPO/scripts/experiment && bash 01_generate_pairs.sh
!cd /content/CRSecPO/scripts/experiment && bash 02_freeze_pairs.sh
%env OPENAI_JUDGE_MODEL=gpt-5-mini
!cd /content/CRSecPO/scripts/experiment && bash 03_train.sh
!cd /content/CRSecPO/scripts/experiment && bash 04_eval_safety.sh
!cd /content/CRSecPO/scripts/experiment && bash 05_aggregate.sh
```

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

With the Drive path above, the scripts work locally in `/content/crsecpo_75_10_15`
and mirror the run to `WORK`. Use a fresh directory for this split and keep the
same split and settings when resuming.

| Artifact | Path under `/content/crsecpo_75_10_15` |
| --- | --- |
| Training candidate answers and outcomes | `pairs/train_outcomes.jsonl` |
| Frozen shared training pairs and selection manifest | `frozen_train/` |
| Adapters and Trainer state | `checkpoints/{sft,dpo,crsecpo}/` |
| Loss per training microbatch and metrics per optimizer step | `checkpoints/<arm>/losses/{microbatches,optimizer_steps}/` |
| Judge counts and underlying response/grade logs | `checkpoints/<arm>/validation/step-*/` |
| Per-model safety results | `eval/{base,sft,dpo,crsecpo}/results.jsonl` |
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
