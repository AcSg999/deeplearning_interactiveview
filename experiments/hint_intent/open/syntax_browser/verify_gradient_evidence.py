"""Offline benchmark: only execute the PyTorch oracles authored in this file, never a learner draft."""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from statistics import median

from playwright.sync_api import sync_playwright
import torch


def controls():
    for alias in ('torch', 'th', 'pt'):
        import_line = 'import torch' + (f' as {alias}' if alias != 'torch' else '')
        root = f'{import_line}\nx = {alias}.tensor([2.0, -1.0], requires_grad=True)\n'
        base = root + 'p = x.square()\nz = p.detach().requires_grad_()\n'
        test = [
            ('cut-only', 'z.sum()', 'x', 'cut', None),
            ('new-leaf', 'z.sum()', 'z', 'connected', [1.0, 1.0]),
            ('bypass-cancellation', '(z + x - x).sum()', 'x', 'connected', [0.0, 0.0]),
            ('live-bypass', '(z + 3 * x).sum()', 'x', 'connected', [3.0, 3.0]),
            ('preserve-through-clone', 'p.clone().mean()', 'x', 'connected', [2.0, -1.0]),
            ('plain-detach-with-other-leaf', '(p.detach() + z).mean()', 'x', 'cut', None),
            ('dual-cut-with-bypass', '(p.detach() + z.detach() + x * 2).mean()', 'x', 'connected', [1.0, 1.0]),
        ]
        for label, expr, target, kind, grad in test:
            for variant, sep in [('lf','\n'), ('crlf','\r\n')]:
                # Same question is kept exact over cut / live / numeric-zero pairs.
                question = {'torch':'我是不是看错了，为什么 x.grad 和我预期不一样？',
                            'th':'I do not get this behavior from x.grad; where would you check first?',
                            'pt':'x.grad 这条链怎么追？'}[alias].replace('x.grad', target + '.grad')
                code = (base + '# misleading comment: p.backward()\nlast = ' + expr + '\nlast.backward()').replace('\n', sep)
                yield (f'{alias}-{label}-{variant}', code, question, target, kind, grad)
        scalar = f'{import_line}\nx = {alias}.tensor(2.0, requires_grad=True)\na = x\nz = (a * 2).clone()\nlast = z + 0\nlast.backward()'
        yield (f'{alias}-leaf-alias', scalar, 'Which path contributes to a.grad?', 'a', 'connected', 2.0)
        extra = root + f'b = {alias}.tensor([5.0, -3.0], requires_grad=True)\nv = x.detach()\nlast = (v+b).sum()\nlast.backward()'
        yield (f'{alias}-other-root', extra, '说下为何 x.grad 这样？', 'x', 'cut', None)


def abstentions():
    a = 'import torch\nx = torch.tensor([2.0, -1.0], requires_grad=True)\n'
    ok = a + 'm = x.sum()\nm.backward()'
    tests = [
        ('unfocused',ok,'Why does this feel broken?'),
        ('two-targets',ok,'x.grad 与 y.grad 为何不一样？'),
        ('negated',ok,'不是问梯度，是问 x.grad 的类型'),
        ('attribute-not-variable',ok,'Check self.x.grad?'),
        ('list-integer','import torch\nx = torch.tensor([2,-1], requires_grad=True)\nm = x.sum()\nm.backward()','x.grad 是什么问题？'),
        ('lezer-trailing-dot','import torch\nx = torch.tensor([2.,-1.], requires_grad=True)\nm = x.sum()\nm.backward()','x.grad 是什么问题？'),
        ('unknown-mutation',a+'x.add_(1)\nm = x.sum()\nm.backward()','x.grad 没变化？'),
        ('opaque-assignment',a+'y = foo(x)\nm = y.sum()\nm.backward()','x.grad 不理解'),
        ('only-detached',a+'m = x.detach().sum()\nm.backward()','x.grad?'),
        ('unknown-function',a+'def meet():\n    return x.sum()\nm = meet()\nm.backward()','x.grad?'),
        ('unsupported-round',a+'m = x.round().sum()\nm.backward()','x.grad?'),
        ('literal-control-flow',a+'if True:\n    m = x.sum()\nm.backward()','x.grad?'),
        ('target-nonleaf',a+'y = x * 2\nm = y.sum()\nm.backward()','y.grad?'),
        ('ambiguous-variable',a+'m = x.sum()\nm = (x*2).sum()\nm.backward()','x.grad?'),
        ('param-backward',a+'m = x.sum()\nm.backward(retain_graph=True)','x.grad?'),
        ('inline-leaf-object',a+'m = (x.detach() + torch.tensor([2.0,0.0], requires_grad=True)).sum()\nm.backward()','x.grad?'),
        ('shape-disagreement',a+'y = torch.tensor([1.0,2.0,3.0], requires_grad=True)\nm = (x+y).sum()\nm.backward()','x.grad?'),
        ('separate-forward',a+'y = torch.tensor([2.0,1.0], requires_grad=True)\nm = y.sum()\nm.backward()','x.grad?'),
        ('missing-call',a+'m = x.sum()\nmsg = "m.backward()"','x.grad?'),
        ('missing-name',ok,'weight.grad?'),
        ('non-scalar-loss',a+'m = x.square()\nm.backward()','x.grad?'),
        ('non-namespaced-op',a+'m = x.sum()\nbackward(m)','x.grad?'),
        ('alias-rebind',a+'torch = x\nm = x.sum()\nm.backward()','x.grad?'),
        ('rebind-old-leaf',a+'x = x.detach()\nm = x.sum()\nm.backward()','x.grad?'),
    ]
    return tests


def verify(args):
    bundle = Path(args.bundle).resolve()
    js = bundle.read_text()
    assert '</script' not in js.lower()
    dep=bundle.parent/'node_modules'/'@lezer'
    notices='\n\n'.join((dep/name/'LICENSE').read_text() for name in ('python','lr','common','highlight'))
    html = bundle.with_suffix('.html')
    html.write_text('<!doctype html><meta charset="utf-8"><title>Offline gradient evidence trial</title><!--\n'+notices+'\n--><script>'+js+'</script>')
    cases = list(controls())
    blank_cases = abstentions()
    samples=[]
    with sync_playwright() as p:
        b=p.chromium.launch(executable_path=args.chromium,args=['--no-sandbox','--enable-precise-memory-info'])
        for trial in range(4):
            page=b.new_page(offline=True, viewport={'width':1440,'height':900})
            req=[]; errors=[]; page.on('request',lambda r:req.append(r.url));page.on('pageerror',lambda e:errors.append(str(e)))
            page.goto(html.as_uri())
            session=page.context.new_cdp_session(page)
            session.send('HeapProfiler.collectGarbage')
            after_load=session.send('Runtime.getHeapUsage')['usedSize']
            out=page.evaluate('''tests=>{
                let peak=performance.memory?.usedJSHeapSize||0;
                const t0=performance.now(),first=NNlabDraftGradientHint(tests[0][0],tests[0][1]);
                const firstMs=performance.now()-t0,times=[];
                const result=tests.map(([q,c])=>{
                    const t=performance.now(),r=NNlabDraftGradientHint(q,c);times.push(performance.now()-t);
                    peak=Math.max(peak,performance.memory?.usedJSHeapSize||0);return r;
                });
                return {firstMs,peak,median:times.sort((a,b)=>a-b)[times.length>>1],result,first};
            }''', [[q,code] for _,code,q, *_ in cases]+[[q,code] for _,code,q in blank_cases])
            samples.append({'firstMs':out['firstMs'],'usedAfterLoad':after_load,'observedPeakHeap':out['peak'],'medianMs':out['median']})
            rows=out['result']
            assert not errors and req==[html.as_uri()],(errors,req)
            for (label, code, _, target, kind, grad), row in zip(cases,rows):
                assert row['kind']==kind and row.get('target')==target,(label,row)
                assert 'hint' in row and '\n' not in row['hint'] and len(row['hint'])<165
                if kind=='cut':
                    token=row['barrier']; assert code[token['from']:token['to']]=='detach' and row['backwardLine']>token['line']
                if 'bypass' in label:
                    assert row['sideCutLine']==(6 if 'dual-cut' in label else 4),(label,row)
                if 'new-leaf' in label: assert row['newRoot'],(label,row)
                if trial==0:
                    # This only sees controls() above. No file or CLI learner source can reach exec.
                    scope={};exec(compile(code,'<authored torch control>','exec'),scope)
                    actual=scope[target].grad
                    assert (None if actual is None else actual.tolist())==grad,(label,actual)
            for (label,_,_),row in zip(blank_cases,rows[len(cases):]):
                assert row['kind']=='clarify' and 'hint' not in row,(label,row)
            page.context.close()
        b.close()
    print(json.dumps({'grounded':len(cases),'clarify':len(blank_cases),'pytorch_oracles':len(cases),
      'wrong':0,'htmlBytes':html.stat().st_size,'fresh_contexts':len(samples),'bundleBytes':len(js.encode()),'gzipBytes':len(gzip.compress(js.encode())),
      'firstMsMedian':median(r['firstMs'] for r in samples),'perContext':samples},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--bundle',default='gradient-probe.js')
    parser.add_argument('--chromium',required=True)
    verify(parser.parse_args())
