"""Research only: learn scope with no draft input, then gate evidence separately."""
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
import re
import unicodedata

import torch
from torch import nn
from torch.nn import functional as F

from candidate_rank_probe import SETS, examples, metric

LABELS = {"clarify":0, "gradient":1, "only_gradient":1, "optimizer":2,
          "only_optimizer":2, "neutral":3}
TRAIN_ADD = {
 "only_gradient": ["step later, tell me what disconnected the loss first",
                   "the weights can wait, inspect the path to the input",
                   "别说学习率，告诉我反传怎么没接上",
                   "不是要改优化器，是想检查导数为什么到不了前面"],
 "only_optimizer": ["the derivative reaches the start; I want to know what receives the update",
                    "ignore backward now, which objects does the optimizer still hold",
                    "反传以后再看，当前模型到底有没有被更新",
                    "不要检查断梯度；现在只问参数是不是绑到了旧的模型"],
 "neutral": ["I'd like a clue about this training code", "只给一个排查方向就行"],
 "clarify": ["don't check the weights or the missing gradients yet",
             "I can see every gradient, and the optimizer is not my question",
             "step is a dance move here, not a training concept",
             "模型和梯度都不用分析，我只想改字体大小",
             "我不问为什么参数不动，也不需要梯度提示",
             "the optimizer mention was from another notebook, not the current question",
             "skip the entire debugging discussion for now"],
}
NEW_TEST = {
 "gradient": ["is there any route from this scalar loss to the variable I began with",
              "算完误差之后，它没把导数送到一开始那份变量上",
              "the downstream computation can run, but upstream grad is empty"],
 "optimizer": ["the copy I use for inference seems to ignore every training step",
               "显示已经做了参数更新，可实际拿出去跑的那一层还是旧数",
               "which instance actually has its coefficients changed"],
 "only_gradient": ["let the update issue sit for a moment; tell me if the chain is still intact",
                   "把权重的事情留到最后，我现在想知道误差沿原路回得去吗",
                   "the weight updates are settled; it's the absent gradient I need help with"],
 "only_optimizer": ["set aside where the derivative goes; inspect which parameter objects are registered",
                    "误差信号能回到起点，这一轮请只看真正被修改的是哪个模型",
                    "the gradients are there. I need a check for why pushing step changes the wrong copy"],
 "neutral": ["如果只能先查一个地方，你会选哪儿", "can you suggest one small diagnostic for this example",
             "脚本跑完没有达到预期，先做什么比较合适"],
 "clarify": ["the optimizer and the gradient are both off limits right now",
             "不要查这两个点，我在给训练曲线加图例",
             "对我来说两处都不重要，别拿它们来判定",
             "I need a keyboard shortcut for stepping through a slide, not an optimizer hint",
             "not looking for technical advice; give me the definition of a museum docent",
             "why is my tensor the wrong size; ignore the optimizer and backpropagation"],
}

def corpus():
    train={k:list(v)+TRAIN_ADD.get(k,[]) for k,v in SETS["train"].items()}
    groups=(train,SETS["validation"],NEW_TEST)
    tokens=[{unicodedata.normalize("NFKC",t).casefold() for vs in split.values() for t in vs} for split in groups]
    assert all(not (a&b) for a,b in combinations(tokens,2))
    return groups

def units(t):
    t=unicodedata.normalize("NFKC",t).casefold().replace("’","'")
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?|[\u3400-\u9fff]|[^\w\s]",t)

def encode(rows, vocab):
    data=[]
    for t in rows:
        ids=[vocab.get(w,1) for w in units(t)[:64]] or [1]
        data.append(ids+[0]*(64-len(ids)))
    return torch.tensor(data)

class Model(nn.Module):
    def __init__(self, count, order):
        super().__init__()
        self.emb=nn.Embedding(count,20,padding_idx=0)
        self.gru=nn.GRU(20,18,batch_first=True) if order else None
        self.read=nn.Sequential(nn.Linear(18 if order else 20,16),nn.Tanh(),nn.Linear(16,4))

    def forward(self, x):
        length=x.ne(0).sum(1).clamp_min(1)
        h=self.emb(x)
        if self.gru:
            h,_=self.gru(h)
            h=h[torch.arange(x.shape[0]),length-1]
        else:
            h=h.sum(1)/length.unsqueeze(1)
        return self.read(h)

def policy(p, a, margin):
    v,s=p.topk(2,dim=1)
    intent=torch.where(v[:,0]-v[:,1]>=margin,s[:,0],0)
    supported=a.gather(1,(intent-1).clamp(0,1).unsqueeze(1)).squeeze(1)
    only=torch.where(a[:,0],1,2)
    return torch.where(intent.eq(3)&a.sum(1).eq(1),only,
        torch.where(intent.ge(1)&intent.le(2)&supported,intent,0))

def unpack(groups):
    return [(q,LABELS[k]) for k,values in groups.items() for q in values]

def run():
    torch.set_num_threads(1)
    train,dev,test=corpus()
    xq=[q for q,k in unpack(train)]
    counts=Counter(w for t in xq for w in units(t))
    vocab={v:i+2 for i,v in enumerate(sorted(counts))}
    x=encode(xq,vocab); y=torch.tensor([k for q,k in unpack(train)])
    def dataset(group,i):
        rows=examples(group,i)
        return encode([q for q,a,k in rows],vocab),torch.tensor([a for q,a,k in rows],dtype=torch.bool),torch.tensor([k for q,a,k in rows]),rows
    dataset_v=dataset(dev,1); dataset_t=dataset(test,2)
    out={"question_families":[len(unpack(s)) for s in (train,dev,test)],"test_pairs":len(dataset_t[-1]),
         "test_answerable":int(dataset_t[2].ne(0).sum()),
         "test_sha256":sha256(json.dumps(dataset_t[-1],ensure_ascii=False).encode()).hexdigest(),"models":{}}
    for name,order in (("DAN",False),("GRU",True)):
        for seed in (281,293,307):
            torch.manual_seed(seed)
            net=Model(len(vocab)+2,order)
            opt=torch.optim.AdamW(net.parameters(),lr=.022,weight_decay=.07)
            weight=y.bincount().float().pow(-.5)
            for _ in range(67):
                opt.zero_grad(set_to_none=True)
                F.cross_entropy(net(x),y,weight=weight).backward()
                opt.step()
            with torch.no_grad():
                pv,pt=(net(z[0]).softmax(1) for z in (dataset_v,dataset_t))
            def score(gap):
                m=metric(policy(pv,dataset_v[1],gap),dataset_v[2]);return (-m["wrong"],m["right"],gap)
            gap=max([i/20 for i in range(20)]+[.98,1.01],key=score)
            pred=policy(pt,dataset_t[1],gap)
            assert torch.all((pred==0)|dataset_t[1].gather(1,(pred-1).clamp(0,1).unsqueeze(1)).squeeze(1))
            raw=policy(pt,dataset_t[1],0)
            family={q:kind for kind,qs in test.items() for q in qs}
            misses=Counter(family[q] for (q,_,y),got in zip(dataset_t[-1],raw.tolist())
                           if got not in (0,y))
            out["models"][f"{name}/{seed}"]={"gap":gap,
                "validation":metric(policy(pv,dataset_v[1],gap),dataset_v[2]),
                "test":metric(pred,dataset_t[2]),
                "no_margin_test":metric(raw,dataset_t[2]),"wrong_by_family_unfiltered":dict(misses),
                "params":sum(p.numel() for p in net.parameters())}
    print(json.dumps(out,indent=2))

if __name__=="__main__":
    run()
