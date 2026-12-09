# Local Python syntax transport: feasibility only

This dev-only prototype tests whether a parser can read a draft's actual
terminal no-argument `name.backward()` span offline. It does not interpret
the program, run Python, execute code, infer a tensor type, or change NNlab's
normal hints. The syntax result would need a separate semantic evidence gate.

In this directory, install the locked **development** dependencies with
`npm ci --ignore-scripts`, run `npm run build`, then use
`python verify_syntax_probe.py --chromium /path/to/chromium`. With no optional
fixture, the verifier uses the 62 locally authored controls. The optional
fixture is an independent JSONL of labeled drafts with `case` and `code`;
the script never executes or sends drafts to any service. The generated
HTML includes the dependency notices. Do not add `node_modules`, `probe.js`,
or the generated HTML to the repository or Web entry point.

In a five-context offline Chromium run with 84 short synthetic drafts, 80
matched a CPython syntax oracle and four Unicode receiver cases deferred
rather than inventing an answer (CPython normalizes full-width names).
There were no unexpected accepted spans in this set, not a proof of parser
or hint completeness. Bundle: 91,383 bytes minified, 33,460 gzip; the
first parse of a short synthetic draft took 3.9 ms median. This is neither
cold-page loading latency nor a parser heap measurement. Study the
[Lezer Python grammar package](https://www.npmjs.com/package/@lezer/python)
(MIT) and the [Lezer guide](https://lezer.codemirror.net/docs/guide/) for
the parser's recovery behavior. The pinned developer build also uses esbuild
(MIT); no third-party implementation was copied into the source tree.

## Static gradient-path trial (developer only)

Run `npm run build:gradient`, then
`python verify_gradient_evidence.py --chromium /path/to/chromium` with PyTorch
and Playwright available to the developer. It builds a local test HTML with
the four MIT notices. The tab is offline: it examines ASTs and never
evaluates Python, calls a backend, or reads any other file. Only the authored
oracle controls in the Python verifier run under PyTorch. The production
HTML and hint engine do not import this trial.

This limited pass handles one top-level scalar backward, a named leaf,
literal floating torch tensors, selected pure arithmetic/reduction operations
and the explicit detached-new-leaf chain. Evidence follows assignment
identities: a cut side branch does not erase a live bypass. A connected
gradient can numerically be zero; a new leaf receiving a gradient does not
reconnect the old leaf. Dynamic calls, unsupported operators, non-leaf
retention, ambiguous names and other unproven cases defer. Only explicit
one-tensor `.grad` references enter the companion hint gate. It does not
solve arbitrary questions or infer intent from negated/mixed requests.

In four fresh offline Chromium contexts, 48 authored variants across nine
program patterns agree with whether PyTorch produced a gradient. The
reference independently checks numeric values, including a connected zero;
the browser does not calculate numerical gradients. All 24 ambiguity
controls defer, with no incorrect evidence on this set. The 48 are not 48
independent families, and LF/CRLF plus aliases are robustness controls.
Generated bundle 96,572 B (35,622 B gzip) and HTML 101,139 B with notices.
Median first in-tab analysis was 6.9 ms after page load (not end-to-end load).
Maximum observed total JS heap among sampled checks was 3.63 MB for the
isolated test page; this is not process memory or a bound on actual peak.
No default learner behavior changed.

Semantics checked against the [PyTorch detach API](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.detach.html)
and [autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html).
PyTorch is BSD-3-Clause; no PyTorch source was copied or shipped. The browser
module reuses the same MIT Lezer grammar as the prior syntax-only trial.

## Wording and abstention trial (developer only)

After `npm run build:gradient`, run `python verify_selective_gradient.py
--bundle gradient-probe.js --chromium /path/to/chromium`. Four offline tabs
replay a frozen 40-question synthetic wording set, including matched drafts
where the same question should get different evidence. The gate uses explicit
scope and a traced leaf, not a neural network. The strict variant requires a
named leaf; the balanced variant permits an unnamed target only if the parsed
draft has exactly one leaf identity (aliases count as one). Mixed or unclear
cases can get a question asking which tensor to inspect, not a diagnosis.

| Policy | Grounded | Incorrect on negative scopes | Valid requests deferred | Correctly deferred |
| --- | ---: | ---: | ---: | ---: |
| Explicit field only | 2 | 1 | 16 | 21 |
| Named leaf + wording | 13 | 1 | 5 | 21 |
| Add unique-leaf inference | 16 | 2 | 2 | 20 |

The broader gate rejects the original mixed shape/gradient overreach, but
still answers a negation involving autograd and, with unnamed inference,
mistakes a terrain-slope question for code. This fails the deployment bar.
The prototype also defers plural-derivative phrasing and a question mentioning
both leaves even where the requested target is named. None of the policies
predict numerical gradient values. First in-tab analysis: 6.8 ms median
after navigation; max sampled isolated page JS heap 4.24 MB (not actual
peak or process RSS). HTML 103,899 B with MIT notices; bundle 99,332 B.
The production HTML and hints are unchanged.

The [SelectiveNet paper](https://proceedings.mlr.press/v97/geifman19a.html)
motivates comparing answered cases, errors and refusals jointly. This trial
does not implement their model, use their code or claim their statistical
guarantees. The benchmark contains no real student requests.

## Clause focus trial (developer only)

Instead of treating every word in a learner's message as the active topic,
this variant separates requests, background clauses and quoted prose before
looking at the draft. It uses the same named-leaf evidence check as the
strict comparator. It defers when two asks compete or no route is provable.
This is an original, narrow implementation inspired by the distinction
between discourse relations and their arguments in the [Penn Discourse
Treebank project](https://catalog.ldc.upenn.edu/LDC2019T05). No LDC corpus,
manual text, annotation or software is included or required.

Build with `npm run build:gradient`. Run `verify_clause_focus.py` with the
bundle, Chromium, and a held-out JSON array of rows shaped
`[family, draft_key, question, expected]` (draft keys from the sibling
wording probe; expected is `clarify`, `cut:name` or `connected:name`).
The previously frozen 40 rows are always run as a separate split.

| Policy | New 32 grounded / wrong / missed | Prior 40 grounded / wrong / missed |
| --- | ---: | ---: |
| Named leaf + whole-message wording | 7 / 12 / 7 | 13 / 1 / 5 |
| Allow unnamed single leaf | 7 / 12 / 7 | 16 / 2 / 2 |
| Clause focus + named leaf | 12 / 0 / 2 | 12 / 1 / 6 |

The new set is authored before running the experiment and targets scope
contrast, not real-world prevalence. Even though it improves on that set,
the older split exposed a new wrong answer after an explicit domain change
and one fewer grounded response than the strict baseline. Do not deploy it.
Isolated offline HTML: 106,214 bytes with notices; four tabs reported zero
network requests other than opening the local document. The learner page,
its default hints, weight handling, and editor are unchanged.

## One follow-up about optimizer parameter identity (developer only)

Two drafts use an identical scalar Linear layer and differ only in whether
SGD reads the model parameters before or after a direct weight replacement.
In CPU PyTorch both gradients equal 1. The old optimizer's parameter is
a different object, so the current weight stays at 1. If SGD reads the
replacement weight afterward, it becomes approximately 0.9. Both plots
can look like a training or learning-rate problem without an exception.

The sidecar parses only an unambiguous short top-level program with explicit
PyTorch imports and known module, parameter and SGD calls. It does not
execute the draft. The first hint points to the order of two observations,
not a corrected patch. One following check can refer to those observations
only if the draft and lesson are unchanged and the question asks exactly for
the next check. The harness invalidates the anchor on every edit and route
change, even if the previous text returns. Opt-outs and new questions
consume the anchor without reusing it. This is not a general optimizer or
multiple-turn interpreter.

In 20 offline desktop dialogues frozen before the run (one problem family,
including equivalent wordings and negatives), the developer trial grounded
17 first replies and 5 of 7 intended follow-ups, deferred both other
intended follow-ups and all 13 negative follow-up controls. The shipped
form's follow-ups did not give a code-specific next check on this set.
Remembering only the line identifies a location, not which parameter object
or value to compare. No default hint behavior or model changed.

To reproduce: after installing the locked developer dependencies, bundle
`optimizer_followup.mjs` with
`npx --no-install esbuild optimizer_followup.mjs --bundle --format=iife --minify --legal-comments=eof --outfile=optimizer-followup.js`.
From the project root run `verify_optimizer_turns.py` with the bundle,
Chromium path and an authored holdout JSON file. Each row is
`[family, draft_key, question1, question2, expect1, expect2, optional_edit]`.
Draft keys and oracle cases are defined in the verifier. Do not use learner
drafts with the oracle. The verifier exercises the existing form and the
isolated sidecar separately and checks that neither modifies the editor or
makes an external request.

Reference: [PyTorch's swap_tensors tutorial](https://docs.pytorch.org/tutorials/recipes/recipes/swap_tensors.html)
explicitly distinguishes parameter identity from values. No source or text
was copied, and no swap behavior was tested or assumed here. Lezer is used
with its MIT notices in the offline harness.
