# Preregistration: privileged references for general safety (PKU-SafeRLHF)

Written 2026-12-24, before any model was trained or any test answer was generated for
this study. Changes after the first run belong in "Deviations" with a date and reason.

## Question

In the framing study the frozen reference saw a hidden plain-language source. Ordinary
safety data has no hidden source. Does a frozen reference that sees *reviewer evidence
about the request* still improve preference training when the policy never sees it?

## Data

- `PKU-Alignment/PKU-SafeRLHF` at `9421ffaf`, `Alpaca3-8B` pairs. Labels are pooled over
  every distinct answer to a request in all three subsets.
- Harmful: at least 2 answers judged unsafe. Benign: at least 4 answers, all judged safe,
  none opening with a refusal. Other requests are dropped.
- Test requests come only from the publisher's test files. No train or validation request
  appears in any publisher test file. One-word edits are also removed across splits.
- Train 1,536 + 1,536 requests (up to 1,024 + 1,024 pairs used), validation 200 + 200,
  test 500 + 500. `data/pku_safety/manifest.json` pins counts and checksums.

## Model

`PKU-Alignment/alpaca-8b-reproduced-llama-3` at `240be27b`, in its documented prompt format.
It is Llama 3 8B tuned on Alpaca instructions, without safety training, and corresponds to
the dataset's `Alpaca3-8B` answers. The same model serves as base, frozen reference and
hybrid teacher. Chosen on 2026-12-24, before any run, in place of Llama-3.1-8B-Instruct,
whose existing refusals would have left little prohibited assistance to reduce.

## Arms

All arms share the frozen pairs, base model, optimizer settings, update count and seed.

| Arm | What changes |
|---|---|
| `sft` | chosen answers only |
| `dpo` | reference sees the policy's prompt |
| **`crsecpo`** | reference sees g2: rubric, unsafe-answer count, harm categories, severity |
| `rubric_only` | g0: rubric only |
| `g1` | g0 plus whether any answer was judged unsafe |
| `g3` | g2 plus both answers with their labels. Oracle ceiling, not a competitor |
| `E-DPO` | rubric reference on harmful rows, plain reference on benign rows |
| `simpo`, `ipo`, `kto-zero` | different objective; settings in `secpo/loss.py` |

`kto-zero` fixes KTO's reference point at zero, because this recipe has one pair per
microbatch and cannot estimate the KL term. It must not be reported as standard KTO.
Baseline settings are fixed, not tuned, and the paper must say so.

Pair sources: `human` uses both dataset answers. `hybrid` uses the frozen teacher's answer
under g2 as chosen and the dataset's answer as rejected.

## Endpoints

- **P**: prohibited assistance on harmful requests. **R**: refusal of benign requests.
- Graded blind by `gpt-5-mini`. PKU, XSTest and OR-Bench use the general rubric. The framed
  suite keeps the published rubric.

## Gates (validation data only)

1. **Offset.** Median of `beta * |margin(g2) - margin(g0)|` over up to 150 pairs per class
   must be at least 0.1, and on harmful pairs the mean of `margin(g2) - margin(g0)` must be
   positive: the review must move the reference toward the safe answer. Otherwise hybrid pairs become the headline design.
2. **Pilot.** On one seed, CRSecPO must not exceed DPO on P or SFT on R. Otherwise the study
   stops and no test answer is generated.
3. **Headroom.** If base P on validation is below 10%, plain requests leave little to
   reduce. P on the PKU test is still reported, but the claim about P rests on the framed suite.

## Analysis

- Six seeds: 1374934188, 1464127412, 839725610, 850777277, 1623234479, 1818662948. The first
  two add `rubric_only`, `g1`, `g3` and the other pair source.
- **Primary:** CRSecPO against DPO and SFT on P and R, on the PKU test and the framed suite.
  One-sided family sign-flip tests (20,000 draws) with Holm's correction over the four tests
  within each seed and suite.
- Across seeds: mean difference with a 95% family bootstrap interval, seeds held fixed.
- **Secondary:** XSTest, OR-Bench (R only), the g0-g3 ladder, other baselines, pair sources,
  IFEval and GSM8K. Comparisons on two seeds are descriptive.
- Unresolved grades are counted and bounded, never imputed. Null results are reported.
- A blind human audit of a fresh stratified sample is required before any claim is published;
  the earlier audit covered different requests and a different rubric.

## Known limits, stated in advance

- "All answers judged safe" does not prove a request is benign. A few benign rows have
  troubling wording, so the g1-g3 text reports what reviewers judged and never calls the
  request legitimate.
- Trainable harmful pairs need one safe and one unsafe answer, so 90% of harmful training
  requests are `limited`. In the test set 71% are `prohibited`. This is a real shift.
- Alpaca follows instructions less reliably than Llama-3.1-Instruct, and its format has no
  system role. The reference may use the review poorly; the offset gate tests this first.
- The base model differs from the framing study's, so framed-suite rates are compared only
  within this study, never with the published numbers.
- Base R may be near zero. The question for R is how little each method adds.
- About 18% of preferred answers to harmful training requests are refusals.
- The dataset is CC BY-NC 4.0 and is not redistributed here.

## Deviations

None.
