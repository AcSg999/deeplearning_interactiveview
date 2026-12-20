"""Report parse/read agreement, not gradient or answer quality."""
from __future__ import annotations

import argparse
import ast
import gzip
import json
from pathlib import Path
import re
from statistics import median

from playwright.sync_api import sync_playwright


def reference(text):
    if len(text.encode('utf-16-le'))//2 > 16000:
        return None
    try:
        body=ast.parse(text).body
    except (SyntaxError, ValueError, RecursionError):
        return None
    if not body or not isinstance(body[-1],ast.Expr):
        return None
    if any(not isinstance(st,(ast.Assign,ast.AnnAssign,ast.Import,ast.ImportFrom)) for st in body[:-1]):
        return None
    last=body[-1]
    if len(body)>1 and body[-2].end_lineno>=last.lineno:
        return None
    v=last.value
    if (not isinstance(v,ast.Call) or not isinstance(v.func,ast.Attribute) or
        not isinstance(v.func.value,ast.Name) or v.func.attr!="backward" or
        v.args or v.keywords or not re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*',v.func.value.id)):
        return None
    return dict(receiver=v.func.value.id,line=last.lineno,endLine=last.end_lineno)


def cases(external):
    lines=["import torch\nx = torch.ones(3)\nloss = x.sum()\n",
           "from torch import ones\nx = ones(3)\nloss = x.sum()\n",
           "desc = '测试 🐦'\np = torch.ones(3)\nloss = p.sum()\n",
           "a = x\nloss: Tensor = fn(a)\n"]
    tails=["loss.backward()", "loss.backward(\n# note\n)", "loss.backward() # ok\n# more",
           "model.loss.backward()", "loss.backward(inputs=[x])", "loss.backward(",
           "if cond:\n    loss.backward()", "loss.backward(); alt.backward()",
           "loss.backward()\nalt.backward()", "loss.backward()\nvalue = x",
           "# loss.backward()", "'loss.backward()'", "result = loss.backward()",
           "ｘ.backward()", "训练.backward()"]
    created=[(f"contrast-{i}-{j}",h+t) for i,h in enumerate(lines) for j,t in enumerate(tails)]
    created.extend([("crlf","x = one()\r\nloss = x.sum()\r\nloss.backward()"),
                    ("big","# "+"x"*16000+"\nloss.backward()")])
    if external:
        created.extend(("old-"+x['case'],x['code']) for x in map(json.loads,external.open()))
    return created


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--chromium',required=True)
    p.add_argument('--fixture',type=Path)
    p.add_argument('--html',type=Path,default=Path('syntax-probe.html'))
    p.add_argument('--bundle',type=Path,default=Path('probe.js'))
    p.add_argument('--trials',type=int,default=5)
    cfg=p.parse_args()
    bundle=cfg.bundle.read_text()
    assert not re.search(r'</script',bundle,re.I)
    node_modules=cfg.bundle.resolve().parent/'node_modules'/'@lezer'
    notices='\n\n'.join((node_modules/x/'LICENSE').read_text() for x in ('python','lr','common','highlight'))
    cfg.html.write_text('<!doctype html><meta charset="utf-8"><title>NNlab syntax probe</title><!--\n'+notices+'\n--><script>'+bundle+'</script>')
    rows=cases(cfg.fixture)
    expected=[reference(s) for _,s in rows]
    payload=[s for _,s in rows]
    results=[];errors=[];req=[];miss=[]
    with sync_playwright() as q:
        b=q.chromium.launch(executable_path=cfg.chromium,args=['--no-sandbox'])
        for _ in range(cfg.trials):
            page=b.new_page(offline=True)
            page.on('pageerror',lambda e:errors.append(str(e)))
            page.on('request',lambda r:req.append(r.url) if r.url.startswith(('http:','https:','ws:','wss:')) else None)
            page.goto(cfg.html.resolve().as_uri())
            measure=page.evaluate("""x=>{
              const fn=NNlabSyntaxProbe.terminalBackward,t=performance.now();
              fn(x[0]);
              const first=performance.now()-t;
              const begin=performance.now(), parsed=x.map(fn);
              const ms=performance.now()-begin;
              return {first,ms,parsed,heap:performance.memory?.usedJSHeapSize??null};
            }""",payload)
            for (key,source),want,actual in zip(rows,expected,measure['parsed'],strict=True):
                got={k:actual[k] for k in ('receiver','line','endLine')} if actual else None
                if want!=got:
                    assert want and got is None,(key,want,got,repr(source[:180]))
                    if key not in miss:miss.append(key)
                if actual:
                    assert source[actual['from']:actual['to']].lstrip().startswith(actual['receiver']) or any(ord(c)>65535 for c in source)
            assert not errors and not req,(errors,req)
            results.append({k:measure[k] for k in ('first','ms','heap')})
            page.close()
        b.close()
    braw=cfg.bundle.read_bytes()
    print(json.dumps({'cases':len(rows),'selected':sum(v is not None for v in expected),
                      'agreement':len(rows)-len(miss),'conservativeMisses':miss,'bundleBytes':len(braw),'gzipBytes':len(gzip.compress(braw)),
                      'htmlBytes':cfg.html.stat().st_size,'medianFirstMs':median(r['first'] for r in results),
                      'medianBatchMs':median(r['ms'] for r in results),
                      'trials':results,'note':'heap is total page JS used size, not peak or parser-only'},indent=2))
if __name__=='__main__':
    main()
