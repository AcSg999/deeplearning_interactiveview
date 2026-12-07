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
