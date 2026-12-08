"""Research only: map an explicit draft binding to one broadcast operation."""
from __future__ import annotations

import ast
import math
import re
from itertools import zip_longest

from retrieval_trial import explicit_request

MAKERS = {"zeros", "ones", "empty", "rand", "randn", "tensor"}
POINTWISE = (ast.Add, ast.Sub, ast.Mult, ast.Div)
LOCATION = re.compile(r"`([a-zA-Z_]\w*)`")
LINE = re.compile(r"\bline\s+(\d{1,5})\b|第\s*(\d{1,5})\s*行", re.I)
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


def literal_shape(node, depth=0):
    """Read numeric, rectangular sample data without evaluating it."""
    if depth > 8:
        return None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        node = node.operand
        if not isinstance(node, ast.Constant):
            return None
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        if type(node.value) is int:
            return () if -(2**63) < node.value < 2**63 else None
        return () if math.isfinite(node.value) else None
    if not isinstance(node, (ast.List, ast.Tuple)):
        return None
    if not node.elts:
        return (0,)
    kids = [literal_shape(v, depth + 1) for v in node.elts]
    return (len(kids), *kids[0]) if kids[0] is not None and all(v == kids[0] for v in kids) else None


def observe(code, target=None, line=None):
    if (target is None and line is None) or len(code) > 16000:
        return None
    try:
        body = ast.parse(code).body
    except (SyntaxError, ValueError, RecursionError):
        return None
    shapes, namespaces, makers = {}, set(), {}
    hits, written = [], 0
    for st in body:
        if isinstance(st, ast.Import) and all(a.name == "torch" for a in st.names):
            aliases = {a.asname or a.name for a in st.names}
            if aliases & (shapes.keys() | makers.keys()):
                return None
            namespaces.update(aliases)
        elif isinstance(st, ast.ImportFrom) and st.module == "torch" and not st.level and all(a.name in MAKERS for a in st.names):
            aliases = {a.asname or a.name for a in st.names}
            if aliases & (shapes.keys() | namespaces):
                return None
            makers.update((a.asname or a.name, a.name) for a in st.names)
        elif isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
            key, value = st.targets[0].id, st.value
            if key in namespaces or key in makers:
                return None
            selected = (target is None or target == key) and (line is None or line == st.lineno)
            if selected or target == key:
                written += 1
            if isinstance(value, ast.Call):
                func = value.func
                maker = makers.get(func.id) if isinstance(func, ast.Name) else (
                    func.attr if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name)
                    and func.value.id in namespaces and func.attr in MAKERS else None)
                if maker == "tensor":
                    shape = literal_shape(value.args[0]) if len(value.args) == 1 and not value.keywords else None
                else:
                    shape = dims(value) if maker else None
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
                if selected:
                    hits.append({"line": st.lineno, "operands": [list(a), list(b)], **detail})
                if "shape" not in detail:
                    # Subsequent statements would not run under the assumed semantics.
                    return hits[0] if selected and written == 1 else None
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
    lines = {int(a or b) for a, b in LINE.findall(question or "")}
    if (not question or len(refs) > 1 or len(lines) > 1 or not (refs or lines)
            or not DIMENSION.search(question) or EXCLUDE.search(question)):
        return {"kind": "clarify", "next_check": "Which single result should we inspect?"}
    finding = observe(code, refs[0] if refs else None, next(iter(lines), None))
    if not finding:
        return {"kind": "clarify", "next_check": "What are the two actual operand shapes on the referenced line?"}
    if "conflict_from_right" in finding:
        hint = "Align the two shapes from the right. At the conflicting axis, check what each operand's axis represents."
        kind = "conflict"
    else:
        hint = "Align the two shapes from the right. Check whether an expanded axis is supposed to pair items or compare every pair."
        kind = "answer"
    return {"kind": kind, **finding, "next_check": hint}
