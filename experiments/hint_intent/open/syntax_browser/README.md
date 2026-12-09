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
