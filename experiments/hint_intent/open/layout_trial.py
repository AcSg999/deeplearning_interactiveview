"""Research only: reason about flattening a known strided tensor, never run a draft."""
from __future__ import annotations

import ast
from math import prod
import re

from linear_trial import answer as baseline, call_name
from retrieval_trial import explicit_request
from shape_trial import LINE, LOCATION, dims

FOCUS = re.compile(r'\b(?:stride|numel|copy|allocat\w*|shar\w*|flatten\w*|view fail)\b|拉平|摊平|存储|内存|独立的数组|元素数|会跟着变', re.I)
OTHER = re.compile(r'\b(?:gradient|backward|detach(?:ed)?|differentia\w*|dtype|optimizer)\b|梯度|反传|数据类型|不是问', re.I)


def integers(nodes):
    result = []
    for n in nodes:
        if isinstance(n, (ast.Tuple, ast.List)) and len(nodes)==1:
            return integers(n.elts) if all(not isinstance(e,(ast.Tuple,ast.List)) for e in n.elts) else None
        neg=isinstance(n,ast.UnaryOp) and isinstance(n.op,ast.USub)
        key=n.operand if neg else n
        if not (isinstance(key,ast.Constant) and type(key.value) is int and abs(key.value)<=10000):
            return None
        result.append(-key.value if neg else key.value)
    return tuple(result)


def contiguous(shape):
    stride=1
    out=[]
    for n in reversed(shape):
        out.append(stride)
        stride*=n
    return tuple(reversed(out))


def flat_without_copy(shape,strides):
    """A flat view needs one arithmetic step in logical row-major order."""
    active=[(n,k) for n,k in zip(shape,strides) if n>1]
    return all(k==next_n*next_k for ((_,k),(next_n,next_k)) in zip(active,active[1:]))


def observe(code,name=None,line=None):
    if len(code)>16000:
        return None
    try:
        tree=ast.parse(code)
    except (SyntaxError,ValueError,RecursionError):
        return None
    aliases=set()
    values={}
    sites=[]
    for st in tree.body:
        if isinstance(st,ast.Import):
            if any(a.name!='torch' or (a.asname or a.name) in aliases|values.keys() for a in st.names):
                return None
            aliases.update(a.asname or a.name for a in st.names)
            continue
        if not (isinstance(st,ast.Assign) and len(st.targets)==1 and isinstance(st.targets[0],ast.Name)):
            return None
        k,call=st.targets[0].id,st.value
        if k in aliases or k in values or not isinstance(call,ast.Call) or call.keywords:
            return None
        fn=call.func
        raw=call_name(fn)
        if not raw or not isinstance(fn,ast.Attribute) or not isinstance(fn.value,ast.Name):
            return None
        src,op=fn.value.id,fn.attr
        if src in aliases and op in {'zeros','ones','empty','rand','randn'}:
            sz=dims(call)
            if not sz or not all(v>0 for v in sz) or prod(sz)>10**8:
                return None
            values[k]=sz,contiguous(sz)
            continue
        if src not in values:
            return None
        shape,strides=values[src]
        args=integers(call.args)
        if args is None:
            return None
        rank=len(shape)
        if op in {'transpose','permute'}:
            if any(not -rank<=axis<rank for axis in args):
                return None
            axes=tuple(a%rank for a in args)
            if op=='transpose' and len(axes)==2:
                order=list(range(rank))
                a,b=axes
                order[a],order[b]=order[b],order[a]
            elif op=='permute' and len(set(axes))==len(axes)==rank:
                order=axes
            else:
                return None
            values[k]=tuple(shape[a] for a in order),tuple(strides[a] for a in order)
        elif op=='contiguous' and not args:
            # PyTorch returns the original tensor if already contiguous. Size-one axes
            # may have noncanonical strides without affecting contiguity.
            canonical=contiguous(shape)
            same=all(n==1 or a==b for n,a,b in zip(shape,strides,canonical))
            values[k]=shape,strides if same else canonical
        elif op in {'view','reshape'} and len(args)==1:
            n=prod(shape)
            decision=('size' if args[0] not in {-1,n} else 'share' if flat_without_copy(shape,strides)
                      else 'blocked' if op=='view' else 'copy')
            sites.append(dict(id='layout',kind='answer',decision=decision,line=st.lineno,key=k,
                              source=src,operation=op,input=list(shape),stride=list(strides),
                              numel=n,requested=args[0],end=st.end_lineno))
            if decision in {'size','blocked'}:
                break
            active=[k for s,k in zip(shape,strides) if s>1]
            values[k]=(n,),((active[-1] if active and decision=='share' else 1),)
        else:
            return None
    selected=[r for r in sites if (name is None or name==r['key']) and (line is None or r['line']<=line<=r['end'])]
    return selected[0] if len(selected)==1 else None


def candidate(question,code):
    q=explicit_request(question)
    if not q or not FOCUS.search(q) or OTHER.search(q):
        return None
    names=set(LOCATION.findall(q))
    lines={int(a or b) for a,b in LINE.findall(q)}
    if len(names)>1 or len(lines)>1:
        return None
    out=observe(code,next(iter(names),None),next(iter(lines),None))
    if not out:
        return None
    out['next_check']={
        'size':'Compare the requested width with the input element count; matching strides cannot change how many values exist.',
        'blocked':'Check stride as well as shape. Ignore size-one axes and check whether each adjacent stride equals the next stride times that axis size.',
        'copy':'Compare the output and its immediate input storage before relying on writes through either name. These strides cannot merge to one flat view.',
        'share':'Check the immediate input, not the original tensor. This flattening shares storage with its immediate input, which may already be a copy.',
    }[out['decision']]
    return out


def answer(question,code,enabled=True):
    base=baseline(question,code)
    if not enabled or base['kind']!='clarify':
        return base
    return candidate(question,code) or base
