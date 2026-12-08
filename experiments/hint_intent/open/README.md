# Open-ended hint evaluation

This experiment measures a different thing from the intent classifier: given an unseen question and a short local draft, does NNlab give a **specific, evidence-grounded next step** without writing the answer? The benchmark is not a runtime corpus.

Run the browser probe with Python, Playwright and a local Chromium. No PyTorch install is needed. It opens the same local HTML as the student, chooses no manual intent, asserts that the draft is untouched, does not execute the draft, and fails on an external request or a page error.

```sh
python experiments/hint_intent/open/probe.py --fixture challenge.jsonl --chromium /path/to/chromium > replies.jsonl
python experiments/hint_intent/open/score.py challenge.jsonl replies.jsonl ratings.jsonl
```

Each fixture record has `family`, `lesson` (default: `mlp`), `question`, and `code`. Freeze a fixture outside any retriever, example-prompt or training corpus. Prefer a split by problem family **and** independent draft shape, not by wording. Use own or permitted examples. Never publish a learner's private draft or question.

Each rating has `family`, `reply_sha256` (SHA-256 of the UTF-8 reply text), `verdict`, and a short `note`. Present replies in shuffled order without identifying the system when comparing models. Do not score by keyword overlap.

- **grounded:** identifies a real fact in this draft and a concrete next check; distinguishes observation from a possible cause.
- **focused_clarification:** if evidence is missing, asks for one discriminating observation.
- **out_of_scope:** correctly declines an unrelated request, without inventing code context.
- **generic:** non-specific fallback or merely restates a keyword.
- **misleading:** recommends inspecting the wrong operator or claims something unsupported.
- **leaks_solution:** gives away the implementation instead of the next check.
- **no_free_text_entry:** the chapter only exposes a fixed guide, not a field for the question. Count separately from a bad reply.

Include no-exception bugs, negated premises, code/context counterfactuals and unrelated requests. Compare against the same sealed fixtures for each candidate. A small trial surfaces failures; it does not establish broad accuracy. Log artifact size, network status, and runtime measurements separately; the browser timings include automation round trips and are not an isolated model latency metric.

Reference: [Automating Human Tutor-Style Programming Feedback](https://www.microsoft.com/en-us/research/publication/automating-human-tutor-style-programming-feedback-leveraging-gpt-4-tutor-model-for-hint-generation-and-gpt-3-5-student-model-for-hint-validation/) motivates conditioning educational feedback on symbolic evidence and validating the usefulness of hints. Its model, prompts and data are not used here.

For a focused UI regression, run `python experiments/hint_intent/open/test_workbench_locations.py --chromium /path/to/chromium`. It checks location-based clarification across the five desktop workbenches and RNN free-text access with the browser offline. This is a behavioral test, not a score for open-ended reasoning.

Run `python experiments/hint_intent/open/test_draft_evidence.py --chromium /path/to/chromium` for development coverage of exact local names, repeated bindings, string/comment masking and stale-draft invalidation. It exercises only syntax evidence, not Python execution, runtime types, or the held-out open-ended benchmark.

Run `test_gradient_trail.py --chromium … --baseline /absolute/path/to/index.html` (with Python) to compare the source-trail mechanism against an earlier static revision. The positive and negative probes are development fixtures; do not include them in an estimate of open-ended generalization.
