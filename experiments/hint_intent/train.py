"""Reproduce the offline hint classification pilot using author-written examples.

Run from the repository root: python experiments/hint_intent/train.py
This script never enables a trained model in index.html.
"""
import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import unicodedata

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DIM = 768
HIDDEN = 24
SEED = 2026
ABSTAIN = "abstain"
SPLITS = ["train", "val", "test"]


def norm(text):
    return unicodedata.normalize("NFKC", text).casefold().strip()


def fnv(s):
    h = 2166136261
    for b in s.encode("utf-8"):
        h = ((h ^ b) * 16777619) & 0xffffffff
    return h % DIM


def vec(text):
    s = norm(text)[:250]
    seq = "^" + re.sub(r"[^\w.]+", " ", s).strip() + "$"
    x = np.zeros(DIM, dtype=np.float32)
    features = [f"c:{seq[i:i+n]}" for n in (2, 3) for i in range(len(seq)-n+1)
                if seq[i:i+n].strip()]
    features += [f"t:{t}" for t in re.findall(r"[a-z_][a-z_.0-9]{1,32}", s)]
    for f in features:
        x[fnv(f)] = 1
    return x / max(1., np.linalg.norm(x))


def load_examples():
    corpus = json.loads((HERE / "examples.json").read_text(encoding="utf-8"))
    rows = {key: [] for key in SPLITS}
    seen = {}
    for label, parts in corpus.items():
        for split in SPLITS:
            for q in parts[split]:
                k = norm(q)
                if k in seen:
                    raise ValueError(f"repeated example in {split} and {seen[k]}")
                seen[k] = split
                rows[split].append((label, q))
    return list(corpus), rows


def model_shape(d, n, hidden):
    rng = np.random.default_rng(SEED)
    if hidden:
        return [rng.normal(0, math.sqrt(2/d), (d, hidden)).astype(np.float32),
                np.zeros(hidden,np.float32),
                rng.normal(0, math.sqrt(1/hidden),(hidden,n)).astype(np.float32),np.zeros(n,np.float32)]
    return [np.zeros((d,n),np.float32),np.zeros(n,np.float32)]


def forward(x,w):
    if len(w)==2:
        return x@w[0]+w[1], None
    hidden=np.maximum(0,x@w[0]+w[1])
    return hidden@w[2]+w[3], hidden


def softmax(z):
    p=np.exp(z-z.max(axis=1,keepdims=True))
    return p/p.sum(axis=1,keepdims=True)


def fit(x,y,n,hidden=0):
    weights=model_shape(x.shape[1],n,hidden)
    mom=[np.zeros_like(w) for w in weights]
    vel=[np.zeros_like(w) for w in weights]
    for i in range(1,221):
        logits,h=forward(x,weights)
        err=softmax(logits)
        err[np.arange(len(y)),y]-=1
        err/=len(y)
        if hidden:
            dh=(err@weights[2].T)*(h>0)
            g=[x.T@dh,dh.sum(axis=0),h.T@err,err.sum(axis=0)]
        else:
            g=[x.T@err,err.sum(axis=0)]
        for index, (w, grad) in enumerate(zip(weights,g)):
            grad+=.018*w if w.ndim==2 else 0
            mom[index]=.9*mom[index]+.1*grad
            vel[index]=.999*vel[index]+.001*grad**2
            w-=.013*(mom[index]/(1-.9**i))/(np.sqrt(vel[index]/(1-.999**i))+1e-8)
    return weights


def rule_predictions(rows):
    # Execute only the repository's own deterministic hint logic, not any student's code.
    code="""
const fs=require('node:fs'), vm=require('node:vm');
const page=fs.readFileSync(process.argv[1],'utf8');
const from=page.indexOf('const hintRules='),to=page.indexOf('function initHints(',from);
if(from<0||to<0)throw new Error('Cannot find the original hint rules');
const ctx={};
vm.runInNewContext(page.slice(from,to),ctx,{timeout:1000});
const examples=JSON.parse(fs.readFileSync(0,'utf8'));
process.stdout.write(JSON.stringify(examples.map(s=>ctx.DLHint.decide(s,'','').key||'abstain')));
"""
    text=json.dumps([t for _,t in rows],ensure_ascii=False)
    run=subprocess.run(["node","-e",code,str(ROOT/"index.html")],input=text,
                       text=True,capture_output=True,check=True)
    return json.loads(run.stdout)


def choices(probs, labels, threshold, gap):
    sort=np.argsort(probs,axis=1)[:,::-1]
    return [labels[j] if p[j]>=threshold and p[j]-p[k]>=gap else ABSTAIN
            for p,(j,k,*_) in zip(probs,sort)]


def card(rows, pred):
    right=sum(p==a and a!=ABSTAIN for (a,_),p in zip(rows,pred))
    wrong=sum(p!=a and p!=ABSTAIN for (a,_),p in zip(rows,pred))
    unsafe=sum(a==ABSTAIN and p!=ABSTAIN for (a,_),p in zip(rows,pred))
    direct=right+wrong
    return {"total":len(rows),"eligible":sum(a!=ABSTAIN for a,_ in rows),
            "right":right,"wrong":wrong,"abstain":len(rows)-direct,
            "unknown_accepted":unsafe,
            "precision_when_answered":round(right/direct,3) if direct else None}


def calibration(rows, probs, labels):
    # Fix the coverage/precision requirement BEFORE looking at the test split.
    valid=[]
    for t in np.linspace(.22,.94,19):
        for g in (0.,.08,.16,.24,.32,.40):
            pred=choices(probs,labels,t,g)
            m=card(rows,pred)
            if m["right"]>=8 and (m["precision_when_answered"] or 0)>=.88 and m["unknown_accepted"]<=1:
                valid.append((m["right"],-m["wrong"],float(t),g,m))
    if not valid:
        return 1.,1.,card(rows,[ABSTAIN]*len(rows))
    _,_,t,g,m=max(valid)
    return t,g,m


def evaluate():
    labels,rows=load_examples()
    x={s:np.stack([vec(q) for _,q in v]) for s,v in rows.items()}
    y=np.asarray([labels.index(k) for k,_ in rows["train"]])
    report={"protocol":{"seed":SEED,"hash_dim":DIM,"hidden":HIDDEN,
        "split_sizes":{k:len(v) for k,v in rows.items()},
        "held_out":"Author-written paraphrases, contrast/negation, multi-intent/out of domain. Not organic user traffic.",
        "gate":"Select threshold using validation only; require >=88% selective precision and <=1 unknown accepted."}}
    baseline={s:rule_predictions(rows[s]) for s in ["val","test"]}
    report["existing_rules"]={s:card(rows[s],baseline[s]) for s in ["val","test"]}
    candidate=None
    for name,hidden in [("linear",0),("mlp",HIDDEN)]:
        w=fit(x["train"],y,len(labels),hidden)
        prob={s:softmax(forward(x[s],w)[0]) for s in ["val","test"]}
        t,g,m=calibration(rows["val"],prob["val"],labels)
        pred=choices(prob["test"],labels,t,g)
        top=[labels[i] for i in np.argmax(prob["test"],axis=1)]
        report[name]={"threshold":round(t,3),"gap":g,"val":m,"test":card(rows["test"],pred),
                      "top1_test_allow_unknown":sum(k==p for (k,_),p in zip(rows["test"],top))}
        if hidden:
            hybrid=[m if r==ABSTAIN and m!=ABSTAIN else r for r,m in zip(baseline["test"],pred)]
            report["rules_then_mlp"]={"test":card(rows["test"],hybrid)}
            report["examples"]=[{"text":q,"expected":k,"rule":r,"mlp":m,"mlp_top1":best}
                for (k,q),r,m,best in zip(rows["test"],baseline["test"],pred,top) if r!=m or m!=k]
            candidate={"labels":labels,"hash_dim":DIM,"cutoff":t,"gap":g,
                       "weights":[v.round(6).tolist() for v in w]}
    return report,candidate


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, help="Optional experimental weight artifact; not loaded by the lesson.")
    args=parser.parse_args()
    report,candidate=evaluate()
    if args.weights:
        args.weights.write_text(json.dumps(candidate,separators=(",",":")),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))
