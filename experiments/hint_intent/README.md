# Offline hint-intent pilot

This is a developer-only benchmark. It does not change the HTML hint experience or the PyTorch lesson runner.

## Reproduce

Requires Python with NumPy and Node.js (which evaluates the existing repository rule engine, not learner code). From the repository root:

```sh
python experiments/hint_intent/train.py
python experiments/hint_intent/train.py --weights mlp-experimental.json
```

- 144 training, 48 validation, 68 held-out evaluator-written examples, in Chinese and English.
- The held-out part contains 56 requests with an intended category and 12 deliberately ambiguous, out-of-domain, or no-hint requests. It is not observed learner behavior.
- Both models receive the same hashed character 2/3-grams and whole code tokens. The candidate is a 768 → 24 ReLU → 9 classifier (eight topics and abstain). The comparison is a linear classifier on the same features and the original HTML rules run verbatim.
- Threshold and margin are selected on validation only; they are not picked to improve these test counts. If validation cannot meet the gate, the system abstains. "Wrong" below includes answering a request that should be clarified or declined.

| 68 held-out examples | Right | Wrong | Abstained |
| --- | ---: | ---: | ---: |
| Current rules | 8 | 3 | 57 |
| Trained MLP | 8 | 4 | 56 |
| Rules, then MLP on abstentions | 13 | 7 | 48 |
| Linear at same validation gate | 0 | 0 | 68 |

Before the confidence filter, MLP selected the expected label (including abstain) in 27/68 versus 26/68 for the linear classifier. The MLP recovered five correctly phrased cases missed by exact rules, but sent four other cases to the wrong category. For example it treated a shape mismatch mentioning weights as a gradients question. On this pilot it did not add coverage without raising false positives. **Do not ship these weights into the UI.** A later experiment should use a new frozen human-reviewed test set, add more independently written examples, and keep mixed intent/negation and explicit opt-out cases separate from easy clues.

### Explicit corrections (separate diagnostics)

`node experiments/hint_intent/contrast-check.mjs index.html experiments/hint_intent/contrast-cases.tsv`

These 33 author-written statements test a narrow, explicit “not X, but Y”
pattern, plus matching controls; they do not estimate performance on real
learner traffic. Of 16 correction scenarios, direct correct routing rose
from 0 to 12 and incorrect routing fell from 3 to 0. The four other cases
appropriately ask for clarification. The 17 controls kept identical behavior.
The 68-case model test remains frozen and is not used to deploy a model.
Inspired by [Price, Zhi & Barnes (ICER 2017)](https://pslcdatashop.web.cmu.edu/DownloadPaper?datasetId=2724&fileId=22481):
retain the one next idea the learner is asking about; do not port SourceCheck's
solution edits or use student traffic. The cue-matching implementation is original.

### Selective fallback comparison (no model enabled)

Run `OPENBLAS_NUM_THREADS=1 python experiments/hint_intent/selective_eval.py`.
This applies a risk/coverage comparison inspired by [Geifman and El-Yaniv
(NeurIPS 2017)](https://papers.neurips.cc/paper_files/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html).
It does not reproduce their statistical guarantee. The same trained MLP is
applied only where the existing rules clarify. Check the confidence and
margin alone, or require agreement among nearby training examples. Pick
those cutoffs on the existing validation split without permitting extra
wrong routes there, then evaluate without adjustment on both test sets.
The 50-case second probe is author-written and has no exact overlap with
the earlier sets; it is not a user study or an estimate of real-world risk.

| Policy | Validation correct / wrong | Frozen original test | New stress probe |
| --- | ---: | ---: | ---: |
| Current offline rules | 23 / 3 | 9 / 3 | 28 / 3 |
| Margin-only fallback | 26 / 3 | 10 / 3 | 28 / 3 |
| Fallback with lexical support | 27 / 3 | 10 / 5 | 29 / 4 |

Neither fallback showed a portable benefit at the existing error rate:
the first gained nothing on the new probe, and the second added errors.
Keep the web lesson's existing clarification path. Do not retune against
these test scores and report the same sets as fresh evidence.

### Behavioral pairs: can the same words mean a different request?

Run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/hint_intent/paired_probe.py`
with CPU PyTorch, NumPy and Node. This freezes 14 original pairs (28 requests)
separately from the training, validation and previous test sets. Following the
paired behavioral testing idea of [Ribeiro et al. (ACL 2020)](https://aclanthology.org/2020.acl-main.442/),
a pair passes only if both answers are appropriate, including a needed
clarification or decline. The wording can shift between a hint and an opt-out,
between two priorities, or from one blocker to an unresolved mix. Two pairs
check a new context that should not change the selected topic. No CheckList
code or dataset is used.

Gates were selected on the existing validation split, before scoring any pair.
A unanimous DAN challenger adds a route only when all three trained seeds agree
on the category and the weakest confidence and margin pass its validation gate.
All fallback policies leave explicit routes from the existing engine intact.

| Policy | Correct hint routes | Wrong routes | Wrong routes on expected abstentions | Both sides correct (of 14) |
| --- | ---: | ---: | ---: | ---: |
| Rules only | 8 | 7 | 4 | 2 |
| Rules + character n-gram MLP | 8 | 8 | 5 | 2 |
| Rules + DAN (each of three seeds) | 8 | 7 | 4 | 2 |
| Rules + unanimous DAN | 8 | 8 | 4 | 2 |

None improved this held-out probe, including consensus. Rules already give a
wrong route in three of the four opt-out pairs. Adding a model only on
clarification cannot fix those existing decisions. A promising next check is
explicit “no hint” scope and a narrow choice when two requests appear, with
fresh paired examples rather than retuning against this audit. Neither a
route nor an abstention score measures usefulness on topics outside the
existing hint bank. No weights or UI changes are part of this experiment.

### Model veto for wrong rule routes (not deployed)

Run `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python experiments/hint_intent/veto_probe.py`
with the same CPU PyTorch, NumPy and Node environment as the paired probe. This
tests the opposite direction from model fallback: a confident disagreement can
only turn a rule's topic into a clarification. It cannot give a hint that the
rules did not give, and cannot change the chosen topic. Thresholds are chosen
on the old validation split, requiring strictly fewer wrong routes without
losing any correct route there. Otherwise the policy leaves the rules alone.

None of the character MLP, three DAN seeds, or DAN consensus passed that
validation gate. On the new 16-pair bank all policies were therefore unchanged:
10 correct routes, 10 wrong routes (all on out-of-scope lookalikes), 12 without a
route, and just 2 pairs with both sides correct. The frozen 68-case test remains
9 correct / 3 wrong. This is a negative deployment result, **not** an estimate of
real usage, and the 32 new authored prompts are not additional training items.
In particular, this does not show what a different validation set would do. We
do not let a model veto hints in the HTML.

[Ovadia et al., NeurIPS 2019](https://research.google/pubs/can-you-trust-your-models-uncertainty-evaluating-predictive-uncertainty-under-dataset-shift/)
motivated testing uncertainty behavior on unfamiliar phrasing separately. No
method, code, corpus, or weights from the paper are included.

### Browser packaging probe (not production)
Run `python experiments/hint_intent/dan_runtime_probe.py --chromium /path/to/chromium --output /tmp/nnlab-dan-probe` with NumPy, CPU PyTorch, Node and Playwright. It reuses the existing author-written DAN split and float validation gate, quantizes each tensor symmetrically, and checks an actual offline `file://` page. The reported navigation time includes a batch verification; first inference and steady-state timing are separate. Generated HTML and weights are experiment artifacts, not part of NNlab. Matching float output decisions only validates packaging: the classifier still adds errors on the held-out probes and is not suitable as a default hint router.
