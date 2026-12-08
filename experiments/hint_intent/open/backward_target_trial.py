"""Resolve an unstated loss only from one exact, terminal scalar backward call."""
from __future__ import annotations

import ast
import re
from gradient_graph_trial import answer as baseline, explain, observe, OTHER
from retrieval_trial import explicit_request
from shape_trial import LINE, LOCATION

BACKWARD = re.compile(r"\b(?:backward|backprop\w*|gradient flow)\b|反传|反向", re.I)
API_LOOKUP = re.compile(r"\b(?:module|package|import|library|namespace)\b|导入|哪个库|模块名",re.I)


def anchor(code):
    if len(code) > 16000:
        return None
    try:
        tree=ast.parse(code)
    except (SyntaxError,ValueError,RecursionError):
        return None
    if not tree.body:
        return None
    st=tree.body[-1]
    if not isinstance(st,ast.Expr) or st.col_offset!=0 or not isinstance(st.value,ast.Call):
        return None
    fn=st.value.func
    if (not isinstance(fn,ast.Attribute) or not isinstance(fn.value,ast.Name) or
            fn.attr!='backward' or st.value.args or st.value.keywords):
        return None
    # Statements on the same line are not guaranteed to form a standalone prefix.
    if len(tree.body)>1 and tree.body[-2].end_lineno>=st.lineno:
        return None
    prefix=''.join(code.splitlines(keepends=True)[:st.lineno-1])
    found=observe(prefix,fn.value.id)
    return (found,st) if found else None


def candidate(question,code):
    q=explicit_request(question)
    if not q or not BACKWARD.search(q) or OTHER.search(q) or API_LOOKUP.search(q):
        return None
    hit=anchor(code)
    if not hit:
        return None
    out,st=hit
    names=set(LOCATION.findall(q))
    lines={int(a or b) for a,b in LINE.findall(q)}
    if names and names!={out['target']}:
        return None
    if len(lines)>1 or any(not st.lineno<=i<=st.end_lineno for i in lines):
        return None
    result=explain(out)
    return {**result,'id':'backward-target','call_line':st.lineno,
            'next_check':f"Line {st.lineno} starts backward from {out['target']}. "+result['next_check']}


def answer(question,code,enabled=True):
    old=baseline(question,code)
    return candidate(question,code) or old if enabled and old['kind']=='clarify' else old
