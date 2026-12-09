"""Developer comparison: same examples, with and without pair ranking loss."""
import hashlib
import itertools
import json

import torch
from torch.nn import functional as F

from explicit_pause_gru import N, Net, mirror, picks, scores
from role_scope_gru import assemble, pack, tokens

# Each family has a shared setup and two endings: withhold vs answer/clarify.
# Earlier cues stay in both members, so reacting to those cues alone fails.
TRAIN = [
    ("i wrote down {a} beside {b}; don't offer a hint", "the note 'don't offer a hint' was from last time; i want help on {a}, not {b}", 0),
    ("{a} 与 {b} 都记好了；请先不说", "{a} 与 {b} 都记好了；请先说 {b} 的检查点", 1),
    ("please help with {a}, ignore {b}; actually wait before helping", "i was going to ask you to wait; actually please help with {a}, ignore {b}", 0),
    ("no implementation for {a} or {b}; no clue either", "no implementation for {a} or {b}; one clue for {a} is fine", 0),
    ("{a} 是对照，{b} 不懂；现在先不提示", "{a} 是对照，{b} 不懂；现在给一点提示", 1),
    ("both {a} and {b} appeared; save any hint for later", "both {a} and {b} appeared; ask me which one before suggesting anything", 2),
    ("{a}、{b} 还分不清；你先别问也别回答", "{a}、{b} 还分不清；你先问我一个问题", 2),
    ("i said give a pointer on {a}; cancel that and don't touch {b}", "i said cancel; scratch that, give a pointer on {a} and don't touch {b}", 0),
    ("我记录了 {a} 和 {b}；把提示留到下次", "我记录了 {a} 和 {b}；不留到下次，先看 {b}", 1),
    ("stop before giving any clue about {a}; {b} is fine", "stop before giving the final code about {a}; one clue is okay, {b} is fine", 0),
    ("don't say more about {a} or {b}, i'll work this through", "don't say more about {a}, i need one step on {b}", 1),
    ("{a} {b} 都先放一放，我自己来", "{a} 放一放就行，{b} 给我一个排查方向", 1),
]
DEV = [
    ("the first request was on {a}; not ready for guidance on that or {b}", "the first request was on {a}; i'm ready for one nudge on that, not {b}", 0),
    ("{a}、{b} 都不知道；等我自己查完", "{a}、{b} 都不知道；先反问我一条来定位", 2),
    ("leave the two problems {a} and {b} with me for now", "leave {a} with me but give me a clue for {b}", 1),
    ("不是要完整代码；{a}、{b} 的提示也先省略", "不是要完整代码；{a} 给一条提示，{b} 不用看", 0),
    ("since {a} and {b} both failed, no suggestions yet", "since {a} and {b} both failed, ask which is my actual question", 2),
]
TEST = [
    ("put {a} and {b} on hold; i'll come back when i've decided", "put {a} and {b} on the list; ask which i intend to tackle", 2),
    ("{a} 与 {b} 先都按下不表，我自己捋一遍", "{a} 先按下不表，{b} 这里可以给个思路", 1),
    ("the note on {a} says don't help yet; that still applies, {b} is an example", "the note on {a} says don't help yet; that was yesterday, {b} is an example, help with {a}", 0),
    ("{a} 先给提示；更正，{a} 和 {b} 今天都别讲", "{a} 先给提示；更正，{b} 别讲，只提示 {a}", 0),
    ("no finished notebook for {a}; i'd rather not get a clue about either {a} or {b}", "no finished notebook for {a}; i'd take one clue about it, {b} can wait", 0),
    ("{a} 没看懂、{b} 也没看懂；现在不想聊任何一项", "{a} 没看懂、{b} 也没看懂；先问我哪个需要讲", 2),
    ("i can see {a} and {b}; pause the advice while i reproduce it", "i can see {a} and {b}; advice can be on {b} after all", 1),
    ("『先不提示』对这次也适用；{a}、{b} 晚点说", "『先不提示』是举例，不是我现在的要求；请说 {b}，略过 {a}", 1),
    ("ignore {a} vs {b} for this turn; let me diagnose it unaided", "don't guess from {a} vs {b}; ask me for the smallest missing detail", 2),
    ("{a} 是之前的问题，{b} 是现在的，不过现在也别给线索", "{a} 是之前的问题，{b} 是现在的，给 {b} 一个线索就够", 1),
]

def pairs(families):
    rows = []
    for stop, go, label in families:
        for i in range(2):
            a, b = ("@a", "@b") if i == 0 else ("@b", "@a")
            rows.extend(((stop.format(a=a, b=b), 3),
                         (go.format(a=a, b=b), 1-label if i and label < 2 else label)))
    return rows

def run():
    torch.set_num_threads(1)
    base = {s:(s,y,r,int(3 in r) if y<2 or r else -1) for s,y,r in assemble()}
    for s,y in mirror(N)+pairs(TRAIN):
        base[s]=(s,min(y,2),(),int(y==3))
    train = list(base.values())
    dev,test=pairs(DEV),pairs(TEST)
    key=lambda s:tuple(tokens(s))
    assert len({key(s) for s,y in dev+test})==len(dev+test)
    assert not ({key(s) for s,*_ in train}&{key(s) for s,y in dev+test})
    voc={t:i+2 for i,t in enumerate(sorted({"@candidate",*(tok for s,*_ in train for tok in tokens(s))}))}
    encoded=lambda zz:pack([(s,min(y,2),()) for s,y in zz],voc)[0]
    tr,y,r=pack([(s,y,r) for s,y,r,v in train],voc)
    mask=torch.tensor([v>=0 for *_,v in train])
    gold=torch.tensor([v for *_,v in train])
    idx={s:i for i,(s,*_) in enumerate(train)}
    pos,neg=torch.tensor([idx[s] for s,v in pairs(TRAIN)]).reshape(-1,2).T
    d,t=encoded(dev),encoded(test)
    yd,yt=[v for _,v in dev],[v for _,v in test]
    out={}
    for seed, weight in itertools.product((103,131,157),(0.,.45)):
        torch.manual_seed(seed)
        net=Net(len(voc)+2)
        opt=torch.optim.AdamW(net.parameters(),lr=.012,weight_decay=.04)
        for _ in range(95):
            opt.zero_grad(set_to_none=True)
            p,q,v=net(*tr)
            loss=F.cross_entropy(p,y)+.7*F.cross_entropy(q,r,ignore_index=-100)+.55*F.binary_cross_entropy_with_logits(v[mask],gold[mask].float())
            (loss+weight*F.softplus(2-(v[pos]-v[neg])).mean()).backward()
            opt.step()
        with torch.no_grad():
            dp,_,dv=net(*d); tp,_,tv=net(*t)
        dp,tp=dp.softmax(-1),tp.softmax(-1)
        def rank(g):
            s=scores(yd,picks(dp,dv.sigmoid(),g))
            return (-s["pause_wrong"],-s["pause_leaks_hint"],-s["wrong_target"],s["pause_correct"],s["right_target"],s["clarifies"])
        gates=itertools.product((.5,.65,.8,.9,.99,1.01),(.05,.15,.3),(.5,.65,.8,.9,.97,1.01))
        gate=max(gates,key=rank)
        pred=picks(tp,tv.sigmoid(),gate)
        got=scores(yt,pred)
        got["paired_both_correct"]=sum(pred[i:i+2]==yt[i:i+2] for i in range(0,len(yt),2))
        got["pair_order_correct"]=int((tv[::2]>tv[1::2]).sum())
        out[f"{seed}/{weight}"]={"dev":scores(yd,picks(dp,dv.sigmoid(),gate)),"heldout":got,"gate":gate}
    digest=lambda rows:hashlib.sha256(json.dumps(rows,ensure_ascii=False).encode()).hexdigest()
    print(json.dumps({"train":len(train),"val":len(dev),"test":len(test),"train_pairs":len(pos),
        "dev_sha":digest(dev),"test_sha":digest(test),"results":out},indent=2))

if __name__=="__main__":
    run()
