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
