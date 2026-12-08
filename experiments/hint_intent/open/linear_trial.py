"""Research only: ground the nn.Linear axis contract in a draft, without running it."""
from __future__ import annotations

import ast
import re

from anchor_trial import route
from retrieval_trial import explicit_request
from shape_trial import DIMENSION, LINE, LOCATION, MAKERS, dims, literal_shape

LAYER = re.compile(r"\b(?:linear|projection|fully.connected|in_features|out_features)\b|全连接|线性层|投影层", re.I)
AXIS = re.compile(r"\blast (?:axis|dimension)|时间轴|最后一维|末轴|输出形状", re.I)
OTHER = re.compile(r"\b(?:gradient|backward|dtype|optimizer|train|learn|initialize)\b|梯度|反传|初始化|不是形状", re.I)


def linear_args(call):
    if len(call.args) > 3:
        return None
    opts = dict(zip(("in_features", "out_features", "bias"), call.args))
    for p in call.keywords:
        if p.arg in opts or p.arg not in {"in_features", "out_features", "bias"}:
            return None
        opts[p.arg] = p.value
    fields = [opts.get(n) for n in ("in_features", "out_features")]
    if "bias" in opts and not (isinstance(opts["bias"], ast.Constant) and type(opts["bias"].value) is bool):
        return None
    if all(isinstance(o, ast.Constant) and type(o.value) is int and 0 <= o.value <= 10000 for o in fields):
        return tuple(o.value for o in fields)
    return None


def call_name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = call_name(node.value)
        return base + "." + node.attr if base else None
    return None


def observe(code, name=None, line=None):
    if len(code) > 16000:
        return None
    try:
        body = ast.parse(code).body
    except (SyntaxError, ValueError, RecursionError):
        return None
    aliases, tensors, layers, results = {}, {}, {}, []
    bound = set()
    for st in body:
        if isinstance(st, (ast.Import, ast.ImportFrom)):
            if isinstance(st, ast.ImportFrom) and (st.level or st.module not in {"torch", "torch.nn"}):
                return None
            for a in st.names:
                full = st.module + "." + a.name if isinstance(st, ast.ImportFrom) else a.name
                if full not in {"torch", "torch.nn", "torch.nn.Linear"} and full not in {"torch."+k for k in MAKERS}:
                    return None
                key = a.asname or (a.name.split(".")[0] if isinstance(st, ast.Import) else a.name)
                if key in bound:
                    return None
                bound.add(key)
                aliases[key] = full if a.asname or isinstance(st, ast.ImportFrom) else key
            continue
        if not (isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name)):
            return None
        key, val = st.targets[0].id, st.value
        if key in bound or not isinstance(val, ast.Call):
            return None
        bound.add(key)
        raw = call_name(val.func)
        if not raw:
            return None
        first, sep, tail = raw.partition(".")
        full = aliases.get(first, "") + (sep+tail if tail else "")
        if full == "torch.nn.Linear":
            layer = linear_args(val)
            if layer is None:
                return None
            layers[key] = layer
        elif full.startswith("torch.") and full[6:] in MAKERS:
            if full == "torch.tensor":
                shape = literal_shape(val.args[0]) if len(val.args)==1 and not val.keywords else None
            else:
                shape = dims(val)
            if shape is None:
                return None
            tensors[key] = shape
        elif raw in layers and not val.keywords and len(val.args)==1 and isinstance(val.args[0], ast.Name):
            shape = tensors.get(val.args[0].id)
            if shape is None:
                return None
            a,b = layers[raw]
            fits = bool(shape) and shape[-1] == a
            out = (*shape[:-1], b) if fits else None
            results.append({"id":"linear","line":st.lineno,"end":st.end_lineno,"key":key,
                            "input":list(shape),"expect":a,"shape":list(out) if out is not None else None})
            if out is None:
                break  # Later statements cannot run after this shape error.
            tensors[key] = out
        else:
            return None
    hits = [r for r in results if (name is None or r["key"]==name) and (line is None or r["line"]<=line<=r["end"])]
    return hits[0] if len(hits)==1 else None


def candidate(question, code):
    q = explicit_request(question)
    if not q or OTHER.search(q) or not (DIMENSION.search(q) or AXIS.search(q) or "维度" in q):
        return None
    refs = set(LOCATION.findall(q))
    lines = {int(a or b) for a,b in LINE.findall(q)}
    if len(refs)>1 or len(lines)>1 or not (refs or lines or LAYER.search(q) or AXIS.search(q)):
        return None
    got = observe(code,next(iter(refs),None),next(iter(lines),None))
    if not got:
        return None
    if got["shape"] is None:
        got["decision"]="conflict"
        hint="Compare the last input dimension with in_features. A scalar has no feature axis; a matching earlier axis does not count."
    else:
        got["decision"]="answer"
        hint="Label the last dimension as features. Compare the axes before it: the layer projects each position independently, not across those axes."
    return {**got,"kind":"answer","next_check":hint}


def answer(question, code, enabled=True):
    base=route(question,code,anchored=True)
    if not enabled or base["kind"]!="clarify":
        return base
    return candidate(question,code) or base
