"""Research only: trace a tiny scalar gradient graph without evaluating learner code."""
from __future__ import annotations

import ast
from dataclasses import dataclass, replace
import re

from layout_trial import answer as baseline, integers
from retrieval_trial import explicit_request
from shape_trial import LINE, LOCATION, literal_shape

FOCUS = re.compile(r'\b(?:grad\w*|backprop\w*|backward|differentiab\w*)\b|梯度|反传|反向|计算图', re.I)
OTHER = re.compile(r'not (?:ask\w* )?about grad|不是问梯度|\b(?:dtype|output width|output shape)\b|数据类型', re.I)


@dataclass(frozen=True)
class Node:
    shape: tuple
    real: bool
    state: str
    reason: str
    line: int


def read_call(node, aliases, values, line):
    if isinstance(node, ast.Name):
        return values.get(node.id)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        a,b=(read_call(v,aliases,values,line) for v in (node.left,node.right))
        if not a or not b or a.shape or b.shape or not (a.real and b.real):
            return None
        # Preserve a verified live path even if the other branch is cut or zero.
        if (a.state=='live') != (b.state=='live'):
            return Node((),True,'live','bypass',line)
        return None
    if not isinstance(node,ast.Call) or not isinstance(node.func,ast.Attribute):
        return None
    op=node.func.attr
    if isinstance(node.func.value,ast.Name) and node.func.value.id in aliases and op=='tensor':
        if len(node.args)!=1 or len(node.keywords)!=1:
            return None
        kw=node.keywords[0]
        if kw.arg!='requires_grad' or not isinstance(kw.value,ast.Constant) or kw.value.value is not True:
            return None
        shape=literal_shape(node.args[0])
        floats=[n for n in ast.walk(node.args[0]) if isinstance(n,ast.Constant) and type(n.value) is float]
        return Node(shape,True,'live','selected',line) if shape and all(shape) and floats else None
    p=read_call(node.func.value,aliases,values,line)
    if p is None:
        return None
    if op=='argmax':
        if len(node.args)+len(node.keywords)>1 or any(k.arg!='dim' for k in node.keywords):
            return None
        a=integers(node.args+[k.value for k in node.keywords])
        if a is None or a and not -len(p.shape)<=a[0]<len(p.shape):
            return None
        j=a[0]%len(p.shape) if a else 0
        shape=p.shape[:j]+p.shape[j+1:] if a else ()
        return Node(shape,False,'cut','argmax',line)
    if node.args or node.keywords:
        return None
    if op=='float':
        return replace(p,real=True)
    if op=='detach':
        return replace(p,state='cut',reason='detach',line=line) if p.state!='cut' else p
    if op=='requires_grad_' and p.real and p.state=='cut':
        # A named receiver can mutate another alias; don't silently treat it as a new value.
        if not isinstance(node.func.value,ast.Call):
            return None
        return replace(p,state='new-leaf')
    if op=='round' and p.real:
        return replace(p,state='zero',reason='round',line=line) if p.state=='live' else None
    if op=='sum':
        return replace(p,shape=(),line=line if p.state=='live' else p.line)
    return None


def observe(code,name=None,line=None):
    if len(code)>16000:
        return None
    try:
        tree=ast.parse(code)
        aliases=set()
        values={}
        assignments=[]
        for st in tree.body:
            if isinstance(st,ast.Import) and len(st.names)==1 and st.names[0].name=='torch':
                key=st.names[0].asname or 'torch'
                if key in aliases or key in values:
                    return None
                aliases.add(key)
                continue
            if not (isinstance(st,ast.Assign) and len(st.targets)==1 and isinstance(st.targets[0],ast.Name)):
                return None
            key=st.targets[0].id
            if key in values or key in aliases:
                return None
            result=read_call(st.value,aliases,values,st.lineno)
            if not result:
                return None
            values[key]=result
            assignments.append((key,result,st.lineno,st.end_lineno))
    except (SyntaxError,ValueError,RecursionError):
        return None
    if not assignments:
        return None
    roots=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and
           isinstance(n.func,ast.Attribute) and n.func.attr=='tensor' and
           isinstance(n.func.value,ast.Name) and n.func.value.id in aliases]
    if len(roots)!=1:
        return None
    matches=[z for z in assignments if (name is None or name==z[0]) and (line is None or z[2]<=line<=z[3])]
    if name is None and line is None:
        matches=matches[-1:]
    if len(matches)!=1:
        return None
    key,r,n,_=matches[0]
    if r.shape or not r.real:
        return None
    return dict(id='target-gradient',kind='answer',decision=r.state+':'+r.reason,target=key,line=r.line,
                target_line=n,backward_possible=r.state!='cut')


def candidate(question,code):
    q=explicit_request(question)
    if not q or not FOCUS.search(q) or OTHER.search(q):
        return None
    names=set(LOCATION.findall(q))
    lines={int(a or b) for a,b in LINE.findall(q)}
    if len(names)>1 or len(lines)>1 or not (names or lines):
        return None
    out=observe(code,next(iter(names),None),next(iter(lines),None))
    if not out:
        return None
    return explain(out)


def explain(out):
    state,why=out['decision'].split(':')
    clue={
        'cut:argmax':'Inspect the tensor immediately after argmax: it is an integer index. Casting it back to float changes the dtype, not its link to the scores.',
        'cut:detach':'Compare whether the input before and after detach has a grad_fn. Later casting cannot restore the detached path.',
        'zero:round':'Check whether the selected scalar still has a grad_fn. The graph exists here, but rounding contributes a zero derivative to the earlier scores.',
        'new-leaf:argmax':'Check the new leaf and the original scores separately. Turning on gradients after choosing an integer index does not restore that earlier path.',
        'new-leaf:detach':'Inspect the new leaf and the original separately. The new leaf can get a gradient without reconnecting across detach.',
        'live:bypass':'Follow each summand separately. One produces no gradient to the scores, but the other still reaches them.',
        'live:selected':'Start with this scalar intentionally, and follow its inputs; this path still reaches the scores. A nearby metric is not automatically part of it.',
    }[state+':'+why]
    return {**out,'next_check':clue}


def answer(question,code,enabled=True):
    old=baseline(question,code)
    return candidate(question,code) or old if enabled and old['kind']=='clarify' else old
