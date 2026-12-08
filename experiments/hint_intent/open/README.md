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

### Experimental retrieval and source gating

`python experiments/hint_intent/open/retrieval_trial.py` compares token overlap,
BM25 lexical ranking, and BM25 restricted to cards with one observed,
top-level attribute-call site. It parses the draft with the Python standard
library; it never imports or executes the draft. Each selected card points to
one line and an independently written next check, not an implementation.
No card is injected into the product: this is a cloud-side research harness,
not an extra Python requirement for users. The lexical-only variants log
candidate selection; without one verified line they cannot claim a grounded
answer. The scope and ambiguity checks are deliberately narrow and shared by
the variants; there is no out-of-domain competence claim.

On the **18 author-written development examples** both lexical baselines had
8 grounded selections, 5 unsupported selections and 5 correct abstentions.
Source gating had 8 grounded selections and 10 correct abstentions. This
exercise is constructed to expose evidence failures (including comments,
parallel candidates and out-of-scope code); it is **not** the independently
frozen open-ended set. Median tens of microseconds are warm Python component
timings on the cloud machine, not browser or model latency. No DAN, MLP or
retriever was shipped in this round. To assess promotion, use new independent
problem families, test the same question against counterfactual drafts, then
compare authored hints with blind adjudication; specifically test cases in
which a real clue exists inside a function or after multi-step data flow, which
this prototype intentionally declines.

Reference: [Robertson & Zaragoza, The Probabilistic Relevance Framework:
BM25 and Beyond](https://doi.org/10.1561/1500000019), §3.4. Formula and
measurement approach only; no publisher prose, third-party dataset,
weights or upstream implementation redistributed.

The `scoped` experiment can inspect a sole straight-line function or a
single class's straight-line `forward`; it leaves helper methods, nested
control flow, and ambiguous scopes outside the evidence region. It still
does not know the receiver's type, actual execution path, or whether
the user is asking about that operator. The scoped challenge was written
and checksummed before running the comparison; no threshold, card or
keyword was tuned to its outputs. Its 16 synthetic probes (7 contrast pairs,
plus 2 standalone) are not an independent human-reviewed benchmark or
an estimate of general competence:

| Variant | Grounded | Correct abstentions | Unsupported selections | Unanswered | Complete pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Top-level evidence | 0 | 9 | 0 | 7 | 1 / 7 |
| Scoped evidence | 6 | 7 | 2 | 1 | 6 / 7 |

The key failure to fix before any deployment: the relevant-looking
softmax call was selected in both members of a learning-rate contrast,
even though the question was not asking how to apply softmax. One newly
phrased unrelated question also was not explicitly declined. So
the experiment improves **source location**, not **intent understanding**.
No frozen product question was used as a training example. The original
8-case deployed-page check is unchanged. The held-out author-written
challenge and its checksum stay outside the repository so the next
development experiment does not silently absorb it.

Test design reference: [Ribeiro et al., CheckList, ACL 2020](https://aclanthology.org/2020.acl-main.442/).
This uses the idea of contrast pairs, not its dataset, templates or code.

A fifth, experimental `focus` variant ranks only the one explicit question
clause and retains the same source-evidence rule. It abstains if multiple
explicit questions compete. This is an intentionally strict comparison, not
a model that reconstructs what a pronoun means. In two separately frozen
author-written challenge sets:

| Set | Approach | Grounded | Correct abstentions | Unsupported | Unanswered | Complete pairs |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| New question-focus probes (16) | Whole message + scoped | 8 | 1 | 7 | 0 | 1 / 5 |
| New question-focus probes (16) | Focus + scoped | 7 | 6 | 1 | 2 | 5 / 5 |
| Previous scope probes (16) | Whole message + scoped | 6 | 7 | 2 | 1 | 6 / 7 |
| Previous scope probes (16) | Focus + scoped | 4 | 8 | 1 | 3 | 4 / 7 |

So do **not** deploy either as a default yet: new unsupported selections fall
from seven to one, but a follow-up like “Why does that make a difference?”
can lose the antecedent, and some negated or unrelated requests still fail.
The tests are small, synthetic and directional; the measured change is
candidate behavior, not user-facing answer quality. Keep both challenge
sets outside retrieval/corpus development. A future candidate should
resolve context for a single unambiguous referent, then ask a specific
clarification if it cannot distinguish the main request from its setup.
Inspired by the problem framing of [Voskarides et al., Query Resolution for
Conversational Search](https://doi.org/10.1145/3397271.3401130); no outside
model, tokenizer, code or training data is used.

### Carrying one exact referent

The research-only `referent` variant starts with `focus`. It can resolve a
bare request like “What happens here?” using one explicitly quoted receiver
and method call in the immediately preceding sentence. The corresponding
parsed call must occur at one unambiguous source location, with the same
receiver and arguments. It does not run the call or infer its receiver's
type. It does not carry unrelated prior words, resolve arbitrary pronouns,
or override an independent route. When the context is not unambiguous, the
existing focus response is unchanged.

On 16 new, author-written probes frozen before comparison (8 contrast
pairs), focused retrieval answered none of the 8 context-dependent requests
and correctly abstained on the other 8. The exact-call variant recovered
all 8 targeted locations and preserved all 8 abstentions. It changed none
of the predictions on the two older 16-case sets, where one unsupported
route remained in each. An explicit batch-size question can still be
misrouted to the model-mode card by the unchanged lexical baseline. The new
set measures exact contextual grounding in a deliberately limited family,
not open-ended QA quality. Nothing is deployed in the HTML.

Reference: [Elgohary et al., Can You Unpack That?](https://aclanthology.org/D19-1605/)
and the [authors' CANARD project page](https://qanta-org.github.io/research/projects/canard.html)
(CC BY-SA 4.0 dataset). We borrow the distinction between a complete
question and a question dependent on context; no dataset, rewrite, model,
or implementation from CANARD is included.

### Evidence for a silent shape bug

`shape_trial.py` explores hints for questions that have no exception and
don't name a PyTorch method. The learner must point to one result in their
question. A deliberately restricted abstract interpreter follows simple
aliases and straight-line literal tensor factories, then aligns the
operand shapes for pointwise +, -, *, or /. It never executes the learner's
source. It locates a shape conflict or flags the axes where broadcasting
expands an operand. The next question is what the axes mean (match items
or compare all pairs), not which reshape to paste. Unknown constructors,
runtime dimensions, control flow, dtype/device, subclass behavior and
general Python are outside this experiment. Shape compatibility is not
proof that the program ran or that its result was intended.

Across six frozen author-written contrast pairs for this one family, the
existing lexical-plus-source candidate abstained on all 12. The prototype
identified seven valid result shapes and one conflicting axis, and
preserved four appropriate clarifications. An independent float64
PyTorch comparison checked 121 shape pairs, including zero extents
(0 with 1 must produce 0, not 1). These are selected syntax probes, not
a score for arbitrary questions. No HTML, trained model, runtime
dependency, or learner data was added.

Reference: [PyTorch broadcasting semantics](https://docs.pytorch.org/docs/stable/notes/broadcasting.html).
The public interface behavior was independently implemented and tested;
no upstream source copied (PyTorch repository is BSD-3-Clause).

The next candidate covers small rectangular numeric `torch.tensor`
literals and an explicit source line instead of requiring a result name.
If both a name and a line are given, they must identify the same result.
It will not guess dynamic contents, shape-changing calls or ragged input.
In a new 12-case sealed exercise, the prior version gave five correct
clarifications; the extension obtained six valid shapes, one conflict and
the same five clarifications. The prior 12 cases were unaffected. This
measures narrow draft grounding, not a general question model.

Direct PyTorch comparison matched 16 of 17 literal probes. The one
intentional abstention was ragged `[[], [1]]`: PyTorch 2.7.1 produced (2,0)
but the prototype did not reinterpret potentially unintended data.
The implementation follows the public [torch.tensor input contract](https://docs.pytorch.org/docs/stable/generated/torch.tensor.html)
and does not copy upstream source or run users' drafts. The HTML is unchanged.

### Stride evidence for a flat tensor

`layout_trial.py` evaluates a short straight-line draft: literal PyTorch allocation,
transpose/permutation, optional default contiguous conversion and one-axis view
or reshape. It links the next check to the selected result or line and names the
immediate input; it never executes the code or promises storage aliasing after
an earlier copy. Shape and element count are not enough to decide whether
flattening can share storage. Arbitrary constructors, zero-sized tensors,
branching, rebinding and multi-axis reshapes are outside this experiment.

The frozen internal trial compared the previous candidate against the stride
check on 24 independently written cases: 10 grounded checks added, 13 correct
clarifications retained, one unanswered prompt and no wrong answers in this
set. Existing 98 tagged draft questions and 8 offline-page responses did not
change. Direct PyTorch checks covered 180 fixed permutations and paths. This
is a research tool only; the browser uses its existing hints. See the official
[view stride contract](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.view.html).

### Follow the selected scalar's gradient

`gradient_graph_trial.py` checks a bounded data-flow graph rooted at one explicit
float tensor. A hard choice (`argmax`) followed by a cast, a detached path, a
rounded path with a zero derivative, and a newly enabled leaf are different
outcomes. A clean branch of a sum can still reach the source. The experiment
defers when more than one graph break competes or the draft uses unknown
control flow, tensor sources, or receiver aliasing.

On a frozen set of 22 mixed-language synthetic questions, this added 10
grounded next checks, kept 10 correct clarifications, left two questions
unanswered, and introduced no wrong routing in that set. There were no changes
in 122 earlier probes or eight offline page replies. Separate real PyTorch
checks used 32 independently assembled expressions. The site still uses its
existing offline implementation. This is not a claim of general question
understanding. PyTorch references: [argmax](https://docs.pytorch.org/docs/stable/generated/torch.argmax.html),
[requires_grad_](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.requires_grad_.html),
and [round derivatives at 2.7.1](https://github.com/pytorch/pytorch/blob/v2.7.1/tools/autograd/derivatives.yaml).

### Choose the actual backward target

`backward_target_trial.py` anchors a gradient question to one unambiguous
terminal scalar `name.backward()` on the current draft. Changing that
receiver alone can change the answer while all operators above it stay the
same. An earlier, conditional or second invocation, explicit arguments,
irrelevant API questions, and mismatched user-named targets defer instead.
It does not execute any learner code.

Frozen comparison: nine newly grounded answers and 13 retained
clarifications in 22 examples; 144 prior probes stayed identical. Real
PyTorch ran 24 separate authored calls to validate what happens when the
receiver switches. The existing offline page does not use this prototype.
The tests use the [PyTorch backward contract](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.backward.html)
and the minimal-pair method from [CheckList](https://aclanthology.org/2020.acl-main.442/),
not either project's implementation.
