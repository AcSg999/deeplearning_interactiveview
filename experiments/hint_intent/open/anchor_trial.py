"""Research-only comparison: check the learner's explicit target before routing."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import json
from pathlib import Path

from retrieval_trial import CARDS, explicit_request, predict
from shape_trial import LINE, LOCATION, shape_hint


def grounded_location(code, result, name, line):
    """Verify the selected outer call's statement, not a random identifier occurrence."""
    if len(code) > 16000:
        return False
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return False
    operators = next((c.operators for c in CARDS if c.id == result["id"]), ())
    nodes = list(ast.walk(tree))
    sites = []
    for st in nodes:
        if not isinstance(st, (ast.Assign, ast.AnnAssign, ast.Expr, ast.Return)):
            continue
        call = st.value
        if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                and isinstance(call.func.value, ast.Name) and call.func.attr in operators
                and call.lineno == result.get("line")):
            sites.append((st, call))
    if len(sites) != 1:
        return False
    st, call = sites[0]
    if line is not None and not st.lineno <= line <= st.end_lineno:
        return False
    if name is None:
        return True
    stores = [n for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and n.id == name]
    if len(stores) > 1:
        return False
    target = (st.targets[0] if isinstance(st, ast.Assign) and len(st.targets) == 1
              else st.target if isinstance(st, ast.AnnAssign) else None)
    return ((isinstance(target, ast.Name) and target.id == name) or call.func.value.id == name
            or (not stores and call.func.attr == name))


def route(question, code, anchored=False):
    """Compare a mere overlay against an evidence check; no code is executed."""
    learned = predict(question, code, "referent")
    if learned["kind"] == "decline":
        return learned
    step = shape_hint(question, code)
    if step["kind"] in {"answer", "conflict"}:
        if learned["kind"] == "answer" and anchored:
            return {"kind": "clarify", "next_check": "Are you asking about the result shape or the other operation?"}
        return {**step, "kind": "answer", "id": "shape"}
    if learned["kind"] != "answer" or not anchored:
        return learned
    focus = explicit_request(question) or ""
    names = set(LOCATION.findall(focus))
    lines = {int(en or zh) for en, zh in LINE.findall(focus)}
    if len(names) > 1 or len(lines) > 1 or ((names or lines) and not grounded_location(
            code, learned, next(iter(names), None), next(iter(lines), None))):
        return {"kind": "clarify", "next_check": "Which exact operation on that line or variable should we inspect?"}
    return learned


def assess(cases, anchored):
    counts = Counter()
    rows = []
    for c in cases:
        response = route(c["question"], c["code"], anchored=anchored)
        if response["kind"] == "answer":
            ok = (response["id"], response.get("line")) == (c["expected"], c.get("line"))
            outcome = "grounded" if ok else "wrong"
        else:
            outcome = "right_abstention" if response["kind"] == c["expected"] else "missed"
        counts[outcome] += 1
        rows.append(dict(case=c["case"], outcome=outcome, response=response))
    return dict(counts=counts, rows=rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cases", type=Path)
    path = cli.parse_args().cases
    data = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    print(json.dumps({name: assess(data, enabled) for name, enabled in
                      (("overlay", False), ("anchored", True))}, ensure_ascii=False, indent=2))
