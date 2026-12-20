"""Train-only supervision for the clause that currently decides whether to pause."""
import hashlib
import itertools
import json

import torch
from torch import nn
from torch.nn import functional as F

from explicit_pause_gru import N, mirror, picks, scores
from paired_pause_gru import TRAIN, pairs
from role_scope_gru import Router, assemble, pack, segmented, tokens

# Appended clauses are context after the decision, not a fresh instruction.
# Each pair is mirrored by anchor identity, but paired families never cross splits.
TRAIN_SUFFIX = ["the results are for a single batch", "正文里还有两列", "no figures were saved",
                "只是两次测量", "the checkpoint is still open", "下次会再测"]
# Supporting clause annotations for TRAIN pairs, 0-based after tokenizer split.
TRAIN_SPANS = [(1,1),(1,1),(1,1),(1,1),(1,1),(1,1),(1,1),(1,1),(1,1),(0,1),(0,0),(0,0)]
DEV = [
 ("{a} 与 {b} 在里面；先保持安静；上个例子很长", "{a} 与 {b} 在里面；先问清我想查哪里；上个例子很长", 2),
 ("don't start on either {a} or {b}; those prints were yesterday", "take one pass over {a}, not {b}; those prints were yesterday", 0),
 ("{a} 与 {b} 我都自己查，线索不用给；只有一个批次", "{a} 不用给线索，{b} 需要一个检查点；只有一个批次", 1),
 ("hold all pointers on {a} and {b}; I haven't rerun this", "i want a pointer on {a}, not {b}; I haven't rerun this", 0),
 ("{a} 和 {b} 的解释先关掉；张量是学生写的", "{a} 看过，想听 {b} 的第一步；张量是学生写的", 1),
]
TEST = [
 ("{a} 按照刚说的先查；改一下，{a}、{b} 都不要讲；我贴了两行", "{a} 按照刚说的先查；改一下，只提示 {b}；我贴了两行",1),
 ("my note says wait on {a}; keep all hints off for {a} and {b}; batch size is two", "my note says wait on {a}; it's a quotation, give one check for {b}; batch size is two",1),
 ("{a} {b} 我自己还要再想一会，不用帮忙；刚才跑在 CPU", "{a} {b} 我还没说清；先向我确认卡在哪个；刚才跑在 CPU",2),
 ("later, not now for any suggestions on {a} or {b}; these shapes came from an example", "later for {a}, a hint now for {b}; these shapes came from an example",1),
 ("给 {a} 和 {b} 的提示我先都不要；屏幕录的还是旧版本", "给 {a} 一条线索，先不考虑 {b}；屏幕录的还是旧版本",0),
 ("no code and no nudge, I'll check {a} and {b} alone; the optimizer has one group", "no code but one nudge on {a} would help, not {b}; the optimizer has one group",0),
 ("we can stop here for {a} and {b}; the first dimension is four", "please ask me whether I mean {a} or {b}; the first dimension is four",2),
 ("我在旁边写了「先别提示」；现在也这么做，{a} 和 {b} 都不讲", "我在旁边写了「先别提示」；那是例句，{b} 仍要提示，{a} 已经会了",1),
 ("don't tell me about {a} yet; not {b} either; this trace has two entries", "don't tell me about {a} yet; one hint on {b} is enough; this trace has two entries",1),
 ("关于 {a} 和 {b}，今天先不继续，我会自己再读；编号是 7", "关于 {a} 和 {b}，我想先选一个，你问我选哪项；编号是 7",2),
]

class Model(Router):
    def __init__(self,n):
        super().__init__(n)
        self.where=nn.Linear(32,1)
        self.act=nn.Linear(32,1)

    def forward(self,x,n,indices,valid,mentions):
        word,h=self.read(nn.utils.rnn.pack_padded_sequence(self.embedding(x),n,batch_first=True,enforce_sorted=False))
        local=torch.cat((h[0],h[1]),-1)
        unpack=nn.utils.rnn.pad_packed_sequence
        point=self.token_pick(unpack(word,batch_first=True,total_length=x.shape[1])[0]).squeeze(-1)[indices][:,:,None,:]
        enc=local[indices]
        turn,f=self.turn(nn.utils.rnn.pack_padded_sequence(enc,valid.sum(1),batch_first=True,enforce_sorted=False))
        ctx=unpack(turn,batch_first=True,total_length=8)[0]
        route=(point+(self.clause_pick(enc)+self.turn_pick(ctx))[:,:,:,None]).masked_fill(~mentions,-1e7).amax(dim=(1,3))
        target=torch.cat((route,self.hold(torch.cat((f[0],f[1]),-1))),dim=-1)
        evidence=self.where(ctx).squeeze(-1).masked_fill(~valid,-1e7)
        act=(self.act(ctx).squeeze(-1)*evidence.softmax(-1)).sum(-1)
        return target,self.role(local),act,evidence

def run():
    torch.set_num_threads(1)
    base={s:(s,y,r,int(3 in r) if y<2 or r else -1,-100) for s,y,r in assemble()}
    for s,y in mirror(N)+pairs(TRAIN):
        base[s]=(s,min(y,2),(),int(y==3),-100)
    for i,(stop,go,label) in enumerate(TRAIN):
        for a,b,order in [("@a","@b",0),("@b","@a",1)]:
            for j,(text,y) in enumerate(((stop,3),(go,1-label if order and label<2 else label))):
                s=text.format(a=a,b=b)
                k=TRAIN_SPANS[i][j]
                assert k<len(segmented(s)),(s,k,segmented(s))
                for q in (s,s+"; "+TRAIN_SUFFIX[i%len(TRAIN_SUFFIX)]):
                    base[q]=(q,min(y,2),(),int(y==3),k)
    rows=list(base.values()); dev,test=pairs(DEV),pairs(TEST)
    key=lambda s:tuple(tokens(s))
    assert len({key(s) for s,y in dev+test})==len(dev+test)
    assert not ({key(s) for s,*_ in rows}&{key(s) for s,y in dev+test})
    voc={t:i+2 for i,t in enumerate(sorted({"@candidate",*(v for s,*_ in rows for v in tokens(s))}))}
    tr,y,r=pack([(s,y,r) for s,y,r,v,k in rows],voc)
    known=torch.tensor([v>=0 for s,y,r,v,k in rows])
    tags=torch.tensor([v for s,y,r,v,k in rows])
    span=torch.tensor([k for s,y,r,v,k in rows])
    tensor=lambda zz:pack([(s,min(y,2),()) for s,y in zz],voc)[0]
    d,t=tensor(dev),tensor(test)
    yd,yt=[v for _,v in dev],[v for _,v in test]
    out={}
    for seed,weight in itertools.product((103,131,157),(0.,.8)):
        torch.manual_seed(seed)
        net=Model(len(voc)+2);optim=torch.optim.AdamW(net.parameters(),lr=.012,weight_decay=.04)
        for _ in range(92):
            optim.zero_grad(set_to_none=True)
            p,rp,v,e=net(*tr)
            loss=F.cross_entropy(p,y)+.7*F.cross_entropy(rp,r,ignore_index=-100)+.55*F.binary_cross_entropy_with_logits(v[known],tags[known].float())
            (loss+weight*F.cross_entropy(e,span,ignore_index=-100)).backward()
            optim.step()
        with torch.no_grad():
            dp,_,dv,_=net(*d);tp,_,tv,_=net(*t)
        dp,tp=dp.softmax(-1),tp.softmax(-1)
        def rank(g):
            q=scores(yd,picks(dp,dv.sigmoid(),g))
            return (-q["pause_wrong"],-q["pause_leaks_hint"],-q["wrong_target"],q["pause_correct"],q["right_target"],q["clarifies"])
        g=max(itertools.product((.5,.65,.8,.9,.99,1.01),(.05,.15,.3),(.5,.65,.8,.9,.97,1.01)),key=rank)
        pred=picks(tp,tv.sigmoid(),g)
        q=scores(yt,pred)
        q["ordered_pairs"]=int((tv[::2]>tv[1::2]).sum())
        q["both_correct"]=sum(yt[i:i+2]==pred[i:i+2] for i in range(0,len(yt),2))
        out[f"{seed}/{weight}"]={"test":q,"calibration":scores(yd,picks(dp,dv.sigmoid(),g)),"gate":g}
    print(json.dumps({"train":len(rows),"span_examples":int(span.ne(-100).sum()),"test":len(yt),
        "test_sha":hashlib.sha256(json.dumps(test,ensure_ascii=False).encode()).hexdigest(),"results":out},indent=2))

if __name__=="__main__":
    run()
