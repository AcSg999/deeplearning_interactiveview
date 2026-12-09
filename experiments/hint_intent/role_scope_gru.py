"""Ablate explicit clause-role supervision on the same training rows.

Routing task only: @a and @b are locally grounded candidate checks. They
can denote two observations about the same API. No text from learners;
no paper data, weights, or code. Compare loss choices with the same model.
"""
from collections import Counter
import hashlib
import json
import numpy as np
import torch
from torch import nn
import clause_scope_gru as old
from scope_order_probe import tokens, test as old_test, val as old_val, grading, fit, vec, softmax, forward

REQ, BACK, NO, PAUSE = range(4)
R = [
 ("why is {x} not updating", REQ), ("no shape information for {x}, where can i see it", REQ),
 ("what stops {x} from receiving a gradient", REQ), ("help me debug why {x} never changes", REQ),
 ("{x} 没有输出是什么原因", REQ), ("想知道 {x} 为什么不参与更新", REQ),
 ("{x} 没梯度，我从哪里查起", REQ), ("我想查的是 {x} 不工作的原因", REQ),
 ("how can i check {x} without rerunning the whole thing", REQ),
 ("i see nothing for {x}, is there something to inspect", REQ),
 ("{x} 不知道在哪定义，给我一点方向", REQ), ("怎么确认 {x} 没有被覆盖", REQ),
 *[(s,REQ) for s in old.POS]
]
B = [
 ("i have already checked {x}", BACK), ("{x} is there for context", BACK), ("{x} is from an earlier test", BACK),
 ("{x} has been fine so far", BACK), ("i know how {x} works", BACK),
 ("{x} is an observation, not a question", BACK), ("i can work out {x} myself", BACK),
 ("{x} 那一项我已经搞懂了", BACK), ("{x} 只是背景", BACK), ("上次测过 {x}", BACK),
 ("{x} 目前能跑通", BACK), ("我记录过 {x} 的输出", BACK), ("不用担心 {x}，已经修好", BACK)
]
N=[(s,NO) for s in old.NEG]
H=[
 ("actually stop for now", PAUSE), ("no hints this time", PAUSE), ("wait until i share the draft", PAUSE),
 ("i want to try on my own first", PAUSE), ("please hold both suggestions", PAUSE),
 ("其实先不要提示", PAUSE), ("我还想自己试", PAUSE), ("先全都别说", PAUSE), ("等我贴代码再说", PAUSE),
 ("不说了，先让我想想", PAUSE), ("no answer yet for {a} or {b}", PAUSE), ("{a} 和 {b} 都不用给提示", PAUSE)
]
# Freshly written, held back as complete conversational families. Matched
# pair changes only candidate identifiers; held controls include late veto.
CASES = [
 ("it isn't {a} i want fixed; what would explain the behavior around {b}", 1),
 ("do you know why {a} ends up empty; i can leave {b} until tomorrow", 0),
 ("{a} is producing nothing; narrow down a cause? it isn't about {b}", 0),
 ("my question isn't about {a} even though it failed too; how do i inspect {b}", 1),
 ("{a} and {b} look like the same call; investigate the former for now", 0),
 ("{a} was only the comparison; could you say what i should measure in {b}", 1),
 ("first i suspected {a}; today i only want a nudge about {b}", 1),
 ("{a} is the unexpected one; {b} is the passing control. any clue where to look", 0),
 ("{a} 跑不通但不是我在问的；我想弄清 {b} 该看哪条信息", 1),
 ("只想问 {a} 哪一步没传过去； {b} 是我用来比较的", 0),
 ("{a} 和 {b} 调的是同一个函数，我只想看前面那次", 0),
 ("{a} 只是我昨天试过的，能帮我推断 {b} 为什么一开始就是空的吗", 1),
 ("{a} 不要解释； {b} 能不能给我一个排查起点", 1),
 ("我这里 {a} 没有更新才是重点， {b} 改得对不对先放一放", 0),
 ("{a} 已经知道答案了，剩下 {b} 该从哪开始", 1),
 ("{a} 和 {b} 都有输出；想看第一个为什么比预期少一维", 0),
 ("i wanted help with {a}, not {b}; scratch that, no pointers today", 2),
 ("{a} had the bug and {b} was working, but let me think without hints", 2),
 ("either {a} or {b} could be wrong; i haven't picked which to investigate", 2),
 ("{a} and {b} are just observations", 2),
 ("{a} 先不要说，刚才问的 {b} 也收回", 2),
 ("{a} 和 {b} 是同一个调用，但我还没决定要问哪次", 2),
 ("本来说只看 {a} 不看 {b} ，算了，这次两个都保留", 2),
 ("{a} 和 {b} 都修复了，先不用任何建议", 2),
]
DEV=[
 ("start from {a} but save {b} for later", 0), ("{a} has facts on it; don't chase that; show a check for {b}",1),
 ("what can i inspect when {a} does not change? {b} works for me",0),
 ("{a} 已验证过；能帮我排查 {b} 吗",1), ("不要用 {a} 的说法。讲 {b} 这一项就行",1),
 ("can we postpone {a} and {b} until i have a reproducible snippet",2),
 ("这只是两条背景 {a} 和 {b} ，不用给任何建议",2), ("我先问 {a} 不问 {b} ，不对，先都不提示",2),
]
def mirror(rows):
    return [(s.format(a=a,b=b),label if not i or label==2 else 1-label)
            for s,label in rows for i,(a,b) in enumerate([('@a','@b'),('@b','@a')])]

def assemble():
    rows = [(s,y,()) for s,y in old.augment()]
    y_lookup={s:y for s,y,_ in rows}
    def put(parts,y,i):
        marks=tuple(role for _,role in parts)
        sep=["; ", "。 ", "? ", "； "][i % 4]
        s=sep.join(q for q,_ in parts)
        for j,(a,b) in enumerate([('@a','@b'),('@b','@a')]):
            text=s.format(a=a,b=b)
            gold=y if j==0 or y==2 else 1-y
            assert text not in y_lookup or y_lookup[text]==gold,(text,y_lookup.get(text),gold)
            rows.append((text,gold,marks))
            y_lookup[text]=gold
    for i,(q,_) in enumerate(R):
        for j,neg in enumerate((B[i%len(B)],N[(i*5)%len(N)])):
            p=(q.format(x="{a}"),REQ)
            o=(neg[0].format(x="{b}"),neg[1])
            put([p,o] if (i+j)%2 else [o,p],0,i+j)
            if i%2==0:
                # Clause request remains affirmative even if a later turn vetoes it.
                put([p,o,H[(i+j)%len(H)]],2,i+j)
    for i,p in enumerate(H):
        a,b=B[i%len(B)],N[i%len(N)]
        put([(a[0].format(x="{a}"),BACK),(b[0].format(x="{b}"),NO),p],2,i)
        put([(N[i][0].format(x="{a}"),NO),(B[i%len(B)][0].format(x="{b}"),BACK)],2,i)
    # Prefer labeled copy if exact wording overlaps the older ablation.
    return list({s:(s,y,tag) for s,y,tag in rows}.values())

def segmented(s):
    chunks=[[]]
    for t in tokens(s):
        if t in (";", "；", ".", "。", "?", "？", "!", "！"):
            if chunks[-1]: chunks.append([])
        else: chunks[-1].append(t)
    return [c for c in chunks if c]

def pack(rows,vocab):
    clauses=[]; layout=[]; local_y=[]; targets=[]
    for s,y,tags in rows:
        ch=segmented(s)
        assert len(ch)<=8
        if tags: assert len(tags)==len(ch),(s,tags,ch)
        start=len(clauses); layout.append((start,len(ch)))
        for chunk in ch:
            targets.append(torch.tensor([[t==a for a in ('@a','@b')] for t in chunk]))
            clauses.append([vocab.get("@candidate",1) if t in ('@a','@b') else vocab.get(t,1) for t in chunk])
        local_y.extend(tags or [-100]*len(ch))
    x=nn.utils.rnn.pad_sequence([torch.tensor(t) for t in clauses],batch_first=True)
    n=torch.tensor([len(c) for c in clauses])
    indices=torch.tensor([[min(i,count-1)+start for i in range(8)] for start,count in layout])
    valid=torch.arange(8)[None,:]<torch.tensor([count for _,count in layout])[:,None]
    mentions=nn.utils.rnn.pad_sequence(targets,batch_first=True)[indices].transpose(2,3)&valid[:,:,None,None]
    assert mentions.any(dim=3).sum(1).min()>=1
    return (x,n,indices,valid,mentions),torch.tensor([y for _,y,_ in rows]),torch.tensor(local_y)

class Router(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.embedding=nn.Embedding(size,16,padding_idx=0)
        self.read=nn.GRU(16,16,batch_first=True,bidirectional=True)
        self.role=nn.Linear(32,4)
        self.turn=nn.GRU(32,16,batch_first=True,bidirectional=True)
        self.clause_pick=nn.Linear(32,1)
        self.turn_pick=nn.Linear(32,1)
        self.token_pick=nn.Linear(32,1)
        self.hold=nn.Linear(32,1)
    def forward(self,x,n,indices,valid,mentions):
        word,h=self.read(nn.utils.rnn.pack_padded_sequence(self.embedding(x),n,batch_first=True,enforce_sorted=False))
        ws=nn.utils.rnn.pad_packed_sequence(word,batch_first=True,total_length=x.shape[1])[0]
        point=self.token_pick(ws).squeeze(-1)[indices][:,:,None,:]
        local=torch.cat((h[0],h[1]),dim=-1)
        enc=local[indices]
        z,f=self.turn(nn.utils.rnn.pack_padded_sequence(enc,valid.sum(1),batch_first=True,enforce_sorted=False))
        cs=nn.utils.rnn.pad_packed_sequence(z,batch_first=True,total_length=8)[0]
        scores=self.clause_pick(enc)+self.turn_pick(cs)
        candidate=(point+scores[:,:,:,None]).masked_fill(~mentions,-1e7).amax(dim=(1,3))
        turn=self.hold(torch.cat((f[0],f[1]),dim=-1))
        return torch.cat((candidate,turn),dim=-1),self.role(local)

def curve(rows,prob):
    out=[]
    for t in (.40,.48,.56,.64,.74,.84,.94,.99,1.01):
        for m in (.03,.10,.18,.30):
            k,p=grading(rows,prob,t,m)
            k['after_hold']=sum(v in (0,1) and y==2 for v,(_,y) in zip(p,rows))
            out.append((k,t,m))
    return out

def summarize(v,dev,sets,predict):
    g=max((n['grounded'],-t,-m) for n,t,m in curve(dev,v) if not n['wrong'])
    tn,mn=-g[1],-g[2]
    out={}
    for name,rows in sets.items():
        prob=predict(rows)
        k,p=grading(rows,prob,tn,mn)
        k['after_hold']=sum(v in (0,1) and y==2 for v,(_,y) in zip(p,rows))
        k['raw']=grading(rows,prob)[0]
        out[name]=k
    return (tn,mn),out

def main():
    torch.set_num_threads(1)
    train=assemble()
    dev=old_val+mirror(DEV)
    sets={'original':old_test,'previous_fresh':old.fresh,'new':mirror(CASES)}
    key=lambda s:tuple(tokens(s))
    assert len({key(s) for s,_ in dev+sum(sets.values(),[])})==len(dev+sum(sets.values(),[]))
    assert not ({key(s) for s,_,_ in train}&{key(s) for s,_ in dev+sum(sets.values(),[])})
    assert all(Counter(tokens(a[0]))==Counter(tokens(b[0])) for a,b in zip(sets['new'][::2],sets['new'][1::2]))
    vocab={s:i+2 for i,s in enumerate(sorted({"@candidate",*[t for s,_,_ in train for t in tokens(s)]}))}
    untag=lambda rows:[(s,y,()) for s,y in rows]
    tr,yy,rr=pack(train,vocab)
    reports={}
    xx=lambda rows:np.stack([vec(s) for s,y in rows])
    w=fit(np.stack([vec(s) for s,y,_ in train]),yy.numpy(),3,24)
    pred=lambda rows:softmax(forward(xx(rows),w)[0])
    reports["char_ngram_mlp"]=dict(zip(("gate","test"),summarize(pred(dev),dev,sets,pred)))
    for seed in [103,131,157]:
        for mode,aw in [('turn_only',0.),('roles',.7)]:
            torch.manual_seed(seed)
            net=Router(len(vocab)+2)
            opt=torch.optim.AdamW(net.parameters(),lr=.012,weight_decay=.04)
            net.train()
            for _ in range(100):
                opt.zero_grad(set_to_none=True)
                y,r=net(*tr)
                task=nn.functional.cross_entropy(y,yy)
                auxiliary=nn.functional.cross_entropy(r,rr,ignore_index=-100)
                (task+aw*auxiliary).backward();opt.step()
            net.eval()
            @torch.no_grad()
            def predict(rows):
                return net(*pack(untag(rows),vocab)[0])[0].softmax(-1).numpy()
            param=sum(p.numel() for p in net.parameters())
            g,s=summarize(predict(dev),dev,sets,predict)
            reports[f'{mode}_{seed}']={'params':param,'gate':g,'test':s}
    print(json.dumps({'train_rows':len(train),'annotated_clauses':int(rr.ne(-100).sum()),
      'role_counts':{str(i):int(rr.eq(i).sum()) for i in range(4)},'dev_rows':len(dev),
      'families':len(CASES),'new_rows':len(sets['new']),
      'test_sha256':hashlib.sha256(json.dumps(sets['new'],ensure_ascii=False).encode()).hexdigest(),
      'reports':reports},indent=2))
if __name__=='__main__':
    main()
