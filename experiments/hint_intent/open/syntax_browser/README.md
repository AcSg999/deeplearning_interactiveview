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
