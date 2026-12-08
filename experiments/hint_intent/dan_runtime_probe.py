"""Pack and benchmark the existing experimental DAN in a standalone offline page."""
import argparse
import base64
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from playwright.sync_api import sync_playwright

from dan_probe import PROBE, subwords, train_dan, token_batch, dan_stats
from selective_eval import calibrate, fallback, read_probe
from train import DIM, card, load_examples, rule_predictions

def pack(model, classes):
    scales = []
    for value in model.parameters():
        a=value.detach().cpu().numpy()
        step=max(float(np.max(np.abs(a)))/127,1e-9)
        q=np.rint(a/step).clip(-127,127).astype(np.int8)
        scales.append([step,base64.b64encode(q.tobytes()).decode("ascii")])
    return dict(dim=DIM,width=24,classes=classes,q=scales)

def verify(chromium, folder):
    labels,splits=load_examples()
    model=train_dan(splits["train"],labels,2026).eval()
    fresh=[tuple(s.split(" ",2))[1:] for s in PROBE.splitlines()]
    val=splits["val"]
    # Keep this gate fixed before any quantized inference or test measurement.
    rules_val=rule_predictions(val)
    gate=calibrate(val,rules_val,dan_stats(model,val),labels,False)
    heldout={"frozen":splits["test"],"stress":read_probe(splits),"unseen":fresh}
    rows=[r for cases in heldout.values() for r in cases]
    tokenizer_controls=["ＳＨＡＰＥ ３×２", "间隔两轴？ reshape", "Straße", "F.forward()",
                        "😅", "中文" * 150, "😊" * 249 + "CNN?", "   "]
    q=[text for _,text in rows]+tokenizer_controls
    with torch.no_grad():
        reference=model(token_batch(rows)).numpy()
    data=pack(model,len(labels))
    js=Path(__file__).with_name("dan_runtime_probe.js").read_text()
    page=folder/"dan-runtime-only.html"
    page.write_text("<!doctype html><meta charset=utf-8><title>Local DAN packaging probe</title><script>\n"+
                    js+"\nwindow.model=nnlabProbeLoad("+json.dumps(data,separators=(",",":"))+");</script>\n")
    cold, inference=[],[]
    stats=None
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=chromium,args=["--no-sandbox"])
        for _ in range(5):
            ctx=browser.new_context(offline=True)
            p=ctx.new_page()
            requests=[];errors=[]
            p.on("request",lambda r:requests.append(r.url) if r.url.startswith(("https:","http:","ws:","wss:")) else None)
            p.on("pageerror",lambda e:errors.append(str(e)))
            start=perf_counter()
            p.goto(page.as_uri())
            packet=p.evaluate("""q=>{
                const one=performance.now(); model.logits(q[0]);
                const first=performance.now()-one;
                const tokens=q.map(s=>model.tokens(s)), logits=q.map(s=>model.logits(s));
                const begin=performance.now();
                for(let i=0;i<16;i++)for(const s of q)model.logits(s);
                return {tokens,logits,first,mean:(performance.now()-begin)/(q.length*16),bytes:model.bytes};
            }""",q)
            assert not requests and not errors,(requests,errors)
            cold.append((perf_counter()-start)*1000)
            inference.append((packet["first"],packet["mean"]))
            assert [subwords(e) for e in q]==packet["tokens"],"tokenizer drift on probe"
            if stats is not None:
                assert packet["logits"]==stats["logits"]
            stats=packet
            ctx.close()
        browser.close()
    m=np.array(stats["logits"][:len(rows)])
    magnitude=np.max(np.abs(m-reference))
    assert magnitude<.45,magnitude
    rank_agreement=int(np.sum(np.argmax(m,axis=1)==np.argmax(reference,axis=1)))
    probs=np.exp(m-m.max(axis=1,keepdims=True));probs/=probs.sum(axis=1,keepdims=True)
    order=np.argsort(-probs,axis=1)
    conf=probs[np.arange(len(m)),order[:,0]]
    margins=conf-probs[np.arange(len(m)),order[:,1]]
    summary={};off=0
    for name,examples in heldout.items():
        hi=off+len(examples); sl=slice(off,hi)
        rules=rule_predictions(examples)
        decisions={"rules":rules,"float":fallback(rules,dan_stats(model,examples),labels,*gate),
                   "int8":fallback(rules,(order[sl,0],conf[sl],margins[sl],np.ones(len(examples)),np.zeros(len(examples))),labels,*gate)}
        def pick(scores):return {key:scores[key] for key in ("total","right","wrong","abstain","unknown_accepted")}
        summary[name]={k:pick(card(examples,v)) for k,v in decisions.items()}
        summary[name]["same_decisions"]=sum(a==b for a,b in zip(decisions["float"],decisions["int8"]))
        off=hi
    return dict(scope="local runtime probe only; not a deployed model or open QA score",
                html_bytes=page.stat().st_size,weights_bytes=stats["bytes"],
                cold_navigation_and_batch_ms=round(median(cold),3),
                first_inference_ms=round(median(i[0] for i in inference),3),
                mean_warm_ms=round(median(i[1] for i in inference),4),
                encoder_matched=len(q),evaluation_rows=len(rows),same_top1=rank_agreement,
                max_logit_error=round(float(magnitude),7),runtime_gate=gate,results=summary)

if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--chromium",required=True)
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    print(json.dumps(verify(args.chromium,args.output),indent=2,ensure_ascii=False))
