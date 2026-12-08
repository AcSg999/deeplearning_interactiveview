"""Research only: map an explicit draft binding to one broadcast operation."""
from __future__ import annotations

import ast
import re
from itertools import zip_longest

from retrieval_trial import explicit_request

MAKERS = {"zeros", "ones", "empty", "rand", "randn"}
POINTWISE = (ast.Add, ast.Sub, ast.Mult, ast.Div)
LOCATION = re.compile(r"`([a-zA-Z_]\w*)`")
DIMENSION = re.compile(r"\b(?:shapes?|axes|axis|dimensions?|broadcast\w*|pair each|against other)\b|形状|维度|广播|逐个配对", re.I)
EXCLUDE = re.compile(r"\b(?:not asking|don't mean|ignore|learning rate|scheduler)\b|先不管|不是问|学习率", re.I)


def broadcast(a, b):
    """Return exact output shape and note which aligned axes expand."""
    axes = []
    for from_right, (left, right) in enumerate(zip_longest(a[::-1], b[::-1], fillvalue=None), 1):
        x, y = (1 if left is None else left), (1 if right is None else right)
        if x != y and 1 not in (x, y):
            return {"conflict_from_right": from_right, "sizes": [x, y]}
        size = y if x == 1 else x  # unlike max(), handles expansion of 1 to 0
        axes.append({"from_right": from_right, "left": left, "right": right, "size": size,
                     "expand_left": x == 1 and size != 1, "expand_right": y == 1 and size != 1})
    return {"shape": [p["size"] for p in axes[::-1]], "axes": axes[::-1]}


def dims(call):
    if call.keywords:
        return None
    args = call.args
    if len(args) == 1 and isinstance(args[0], (ast.Tuple, ast.List)):
        args = args[0].elts
    elif not args:
        return None
    if len(args) <= 8 and all(isinstance(x, ast.Constant) and type(x.value) is int and 0 <= x.value <= 10000 for x in args):
        return tuple(x.value for x in args)
    return None


def observe(code, target):
    if len(code) > 16000:
        return None
    try:
        body = ast.parse(code).body
    except (SyntaxError, ValueError, RecursionError):
        return None
    shapes, namespaces, makers = {}, set(), set()
    hits, written = [], 0
    for st in body:
        if isinstance(st, ast.Import) and all(a.name == "torch" for a in st.names):
            aliases = {a.asname or a.name for a in st.names}
            if aliases & (shapes.keys() | makers):
                return None
            namespaces.update(aliases)
        elif isinstance(st, ast.ImportFrom) and st.module == "torch" and not st.level and all(a.name in MAKERS for a in st.names):
            aliases = {a.asname or a.name for a in st.names}
            if aliases & (shapes.keys() | namespaces):
                return None
            makers.update(aliases)
        elif isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
            key, value = st.targets[0].id, st.value
            if key in namespaces or key in makers:
                return None
            if key == target:
                written += 1
            if isinstance(value, ast.Call):
                func = value.func
                allowed = (isinstance(func, ast.Name) and func.id in makers or
                           isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name)
                           and func.value.id in namespaces and func.attr in MAKERS)
                shape = dims(value) if allowed else None
                if shape is None:
                    return None
                shapes[key] = shape
            elif isinstance(value, ast.Name) and value.id in shapes:
                shapes[key] = shapes[value.id]
            elif (isinstance(value, ast.BinOp) and isinstance(value.op, POINTWISE)
                    and isinstance(value.left, ast.Name) and isinstance(value.right, ast.Name)
                    and value.left.id in shapes and value.right.id in shapes):
                a, b = shapes[value.left.id], shapes[value.right.id]
                detail = broadcast(a, b)
                if key == target:
                    hits.append({"line": st.lineno, "operands": [list(a), list(b)], **detail})
                if "shape" not in detail:
                    # Subsequent statements would not run under the assumed semantics.
                    return hits[0] if key == target and written == 1 else None
                shapes[key] = tuple(detail["shape"])
            else:
                return None
        elif isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and isinstance(st.value.value, str):
            pass  # static docstring, never evidence
        else:
            return None
    return hits[0] if written == 1 and len(hits) == 1 else None


def shape_hint(message, code):
    """Return one conditional observation and a non-solution next check."""
    question = explicit_request(message)
    refs = LOCATION.findall(question or "")
    if (not question or len(refs) != 1 or not DIMENSION.search(question)
            or EXCLUDE.search(question)):
        return {"kind": "clarify", "next_check": "Which single result should we inspect?"}
    finding = observe(code, refs[0])
    if not finding:
        return {"kind": "clarify", "next_check": "What are the two actual operand shapes on the referenced line?"}
    if "conflict_from_right" in finding:
        hint = "Align the two shapes from the right. At the conflicting axis, check what each operand's axis represents."
        kind = "conflict"
    else:
        hint = "Align the two shapes from the right. Check whether an expanded axis is supposed to pair items or compare every pair."
        kind = "answer"
    return {"kind": kind, **finding, "next_check": hint}
