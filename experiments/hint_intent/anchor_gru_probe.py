"""Apply a shared scorer to GRU states at candidate sites, not arbitrary class IDs."""
from importlib.util import spec_from_file_location,module_from_spec
from pathlib import Path
import json,hashlib
import numpy as np,torch
from torch import nn
spec=spec_from_file_location("prior",Path(__file__).with_name("scope_order_probe.py"))
prior=module_from_spec(spec); spec.loader.exec_module(prior)
fresh_specs=[
 "leave {other} until later; i want to inspect {want} right now",
 "could i see what is wrong with {want}, rather than {other}",
 "i'm done with {other}; can we check {want} before anything else?",
 "can we start from {want}? no need to touch {other}",
 "先不用处理 {other} ，我现在想排查 {want}",
 "先给 {want} 一条线索， {other} 晚些再问",
 "先放下 {other} 这个，帮我看一下 {want} 的问题",
 "这一轮讨论 {want} ， {other} 不用回答",
 "before we look into {other}, can you tell me what to check for {want}?",
 "不是要说 {other} ，先回答 {want} 这一个就好",
]
fresh_pause=[
 "no hints yet for {a} or {b}; just give me a minute",
 "我想自己试试 {a} 和 {b} ，都暂时不说",
 "neither {a} nor {b} right now, please wait",
 "{a} 和 {b} 都不用讲，等我先试一次",
 "don't answer my questions about {b} or {a} yet"
]
fresh=prior.samples(fresh_specs,fresh_pause)
assert all(t not in {s for s,_ in prior.train+prior.val+prior.test} for t,_ in fresh)
# Only the original train and calibration are fit; original stress and fresh
# tests stay separate. A and B share the same embedding and scoring head.
def train_shared(seed):
    torch.manual_seed(seed)
    e=nn.Embedding(len(prior.keys)+2,16,padding_idx=0)
    g=nn.GRU(16,20,batch_first=True,bidirectional=True)
    run=nn.Sequential(nn.Linear(40,16),nn.Tanh(),nn.Linear(16,2))
    opt=torch.optim.AdamW([*e.parameters(),*g.parameters(),*run.parameters()],lr=.013,weight_decay=.035)
    a,b=prior.keys["@a"],prior.keys["@b"]
    def logits(rows):
        xx,n,y=prior.xyz(rows)
        a0,b0=xx.eq(a),xx.eq(b)
        assert a0.sum(1).min()==1 and b0.sum(1).min()==1
        emb=e(torch.where(b0,a,xx))
        packed=nn.utils.rnn.pack_padded_sequence(emb,n,batch_first=True,enforce_sorted=False)
        hidden=nn.utils.rnn.pad_packed_sequence(g(packed)[0],batch_first=True)[0]
        a1,b1=run(hidden[a0]),run(hidden[b0])
        return torch.stack((a1[:,0],b1[:,0],(a1[:,1]+b1[:,1])/2),1),y
    for _ in range(135):
        opt.zero_grad(set_to_none=True)
        x,y=logits(prior.train);nn.functional.cross_entropy(x,y).backward();opt.step()
    with torch.no_grad():
        vv=[logits(data)[0].softmax(-1).numpy() for data in (prior.val,prior.test,fresh)]
    return vv,sum(v.numel() for m in (e,g,run) for v in m.parameters())
models={}
for name,func in [('MLP char ngram',lambda held:prior.train_mlp(prior.vec,held)),('BiGRU single head 101',lambda held:prior.train_seq(101,held)),('BiGRU single head 102',lambda held:prior.train_seq(102,held))]:
    (v,orig),n=func(None)
    (_,new),_=func(fresh)
    gate=prior.calibrate(v)
    models[name]={"parameters":n,"old_test":prior.grading(prior.test,orig,*gate)[0],"new_test":prior.grading(fresh,new,*gate)[0],"validation_gate":gate}
for seed in [101,102]:
    (v,orig,new),n=train_shared(seed)
    gate=prior.calibrate(v)
    models["Shared-anchor BiGRU "+str(seed)]={"parameters":n,"old_test":prior.grading(prior.test,orig,*gate)[0],
     "new_test":prior.grading(fresh,new,*gate)[0],"new_ungated":prior.grading(fresh,new)[0],"validation_gate":gate}
print(json.dumps({"fresh_rows":len(fresh),"digest":hashlib.sha256(json.dumps(fresh,ensure_ascii=False).encode()).hexdigest(),"models":models},indent=2))
