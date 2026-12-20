"""Compare a clause-oriented prototype against the prior wording gates.

User drafts are never executed: only our already-frozen, authored programs
are supplied as static inputs to the actual offline browser parser.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from playwright.sync_api import sync_playwright
from verify_selective_gradient import arena, frozen


def score(rows, answers):
    counts = {"grounded": 0, "correct_defer": 0, "missed": 0, "wrong": 0}
    problems = []
    for (family, _, _, expected), result in zip(rows, answers, strict=True):
        got = result["kind"]
        if got != "clarify":
            got += ":" + result["target"]
            assert "\n" not in result["hint"] and len(result["hint"]) < 165
        else:
            assert "hint" not in result
        if got == expected:
            counts["correct_defer" if got == "clarify" else "grounded"] += 1
        else:
            counts["missed" if got == "clarify" else "wrong"] += 1
            problems.append([family, expected, got])
    return {**counts, "problems": problems}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--chromium", required=True)
    parser.add_argument("--holdout", type=Path, required=True)
    opts = parser.parse_args()
    payload = opts.holdout.read_bytes()
    held = json.loads(payload)
    rows = [*frozen, *held]
    snippets = [[q, arena[d]] for _, d, q, _ in rows]
    bundle = opts.bundle.resolve()
    js = bundle.read_text()
    assert "</script" not in js.lower()
    dep = bundle.parent / "node_modules" / "@lezer"
    license_notes = "\n\n".join((dep / n / "LICENSE").read_text() for n in ("python", "lr", "common", "highlight"))
    html = bundle.with_name("clause-focus-offline.html")
    html.write_text("<!doctype html><meta charset=utf-8><!--\n" + license_notes + "\n--><script>" + js + "</script>")
    ms, heaps, checks = [], [], []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=opts.chromium,
                                     args=["--no-sandbox", "--enable-precise-memory-info"])
        for _ in range(4):
            page = browser.new_page(offline=True)
            req, errors = [], []
            page.on("request", lambda r: req.append(r.url))
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(html.as_uri())
            r = page.evaluate("""rows => {
              const start = performance.now();
              NNlabClauseGradientHint(...rows[0]);
              const firstMs = performance.now() - start;
              let heap = 0;
              const checks = rows.map(([q, code]) => {
                const outcomes = [
                  NNlabSelectiveGradientHint(q, code, 'strict'),
                  NNlabSelectiveGradientHint(q, code),
                  NNlabClauseGradientHint(q, code)
                ];
                heap = Math.max(heap, performance.memory.usedJSHeapSize);
                return outcomes;
              });
              return {firstMs, heap, checks};
            }""", snippets)
            assert req == [html.as_uri()] and not errors, (req, errors)
            checks.append(r["checks"])
            ms.append(r["firstMs"])
            heaps.append(r["heap"])
            page.close()
        browser.close()
    assert all(c == checks[0] for c in checks)
    by_policy = [list(a) for a in zip(*checks[0], strict=True)]
    fields = {}
    for name, a in zip(("strict", "balanced", "clause"), by_policy, strict=True):
        fields[name] = {"prior_frozen": score(frozen, a[:len(frozen)]),
                        "new_frozen": score(held, a[len(frozen):])}
    print(json.dumps({"scores": fields, "new_holdout_sha256": sha256(payload).hexdigest(),
                      "standalone_html_bytes": html.stat().st_size, "first_ms_median": median(ms),
                      "sampled_heap_max_bytes": max(heaps)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
