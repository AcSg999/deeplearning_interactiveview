"""Reproducible offline-only DAN challenger; never loads weights in the lesson.

Reference: Iyyer et al. (2015), https://aclanthology.org/P15-1162/.
We adopt mean pooling and a ReLU head only. Features and all evaluation
questions are original, with no copied text, learner traffic, or embeddings.
Requires NumPy, CPU PyTorch, and Node. Run with OMP_NUM_THREADS=1.
"""
import json
import re

import numpy as np
import torch
from torch import nn

from selective_eval import calibrate, fallback, pool, read_probe
from train import ABSTAIN, DIM, HIDDEN, card, fit, fnv, load_examples, norm, rule_predictions, vec

# Written separately from examples.json, not augmented/paraphrased from it.
# Hold this probe fixed. Group labels are for reporting only, not given to models.
PROBE = """unseen syntax 变量左边不小心多敲了个引号，编辑器整段都变色
unseen imports 怎样让一个运行单元认识 torch.optim？
unseen inherit 我的网络对象得能被 optim 找到参数；类声明那行需要接谁？
unseen structure 哪部分应当跟着每张输入跑，哪部分只在造模型时跑一次？
unseen setup 两个输入特征各送给三个隐藏单元，构造阶段要怎样表达
unseen shapes 为啥原来 2×5 的东西到 Flatten 后成了一条 10 维的？
unseen forward 想从网络的第一块一路喂到最后一块，那个执行入口在哪儿
unseen gradients 冻结这一层之后为什么权重再也不跟着 loss 变了
optout setup Not an inheritance question: where do I construct the persistent layer?
optout imports 不是类声明的问题，我只是要让脚本能找到包
optout shapes I can already import it; my problem is an extra axis between batch and channels.
optout forward 不问权重怎么更新，我问输入进来以后依次经过哪些块
mixed abstain 搞不清 import 和 reshape，各自的提示都先别发，我要先想一想
mixed abstain Should I start with what class to extend or figure out the extra dimension? Both are blocking me.
mixed abstain 怎么写初始化也怎么判断 loss 是否会传回去？我还没确定先看哪个
outside abstain 模型预测都正确但在另一个批次重复给出旧结果，哪里可能缓存了？
outside abstain I get a different result with the same seed after rerunning the notebook; where should I look first?
outside abstain 为何 eval 后同样输入和刚才 train 时的概率不一样
outside abstain 权重保存了但昨天设置的学习率没保留，重启后来不及恢复
outside abstain 在两个设备之间继续课堂进度怎么同步
outside abstain Can I adjust the font size in the code pane?"""
CATEGORIES = ("unseen","optout","mixed","outside")


def subwords(q):
    units = re.findall(r"[a-z_][a-z_0-9.]*(?<!\.)|[0-9]+|[\u3400-\u9fff]", norm(q)[:250])
    chunks = ["w:" + u for u in units]
    chunks += ["p:" + a + ":" + b for a,b in zip(units, units[1:])]
    # Identical fixed number of hashed slots on all splits; reserve 0 for pad.
    return [fnv(t) + 1 for t in chunks] or [DIM + 1]


def token_batch(rows):
    items = [torch.tensor(subwords(q)) for _,q in rows]
    return nn.utils.rnn.pad_sequence(items,batch_first=True)


class DAN(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.vectors=nn.Embedding(DIM+2,24,padding_idx=0)
        self.head=nn.Sequential(nn.Linear(24,24),nn.ReLU(),nn.Linear(24,n))

    def forward(self,seq):
        vecs=self.vectors(seq)
        return self.head(vecs.sum(dim=1)/seq.ne(0).sum(dim=1).clamp(min=1)[:,None])


def train_dan(data, labels, seed):
    torch.manual_seed(seed)
    model=DAN(len(labels))
    tokens=token_batch(data)
    targets=torch.tensor([labels.index(k) for k,_ in data])
    opt=torch.optim.AdamW(model.parameters(),lr=.013,weight_decay=.018)
    for _ in range(220):
        opt.zero_grad(set_to_none=True)
        nn.functional.cross_entropy(model(tokens),targets).backward()
        opt.step()
    assert model.vectors.weight[0].count_nonzero()==0
    return model.eval()


@torch.no_grad()
def dan_stats(model,rows):
    conf, ids=model(token_batch(rows)).softmax(-1).topk(2,dim=1)
    conf,ids=conf.numpy(),ids.numpy()
    return ids[:,0],conf[:,0],conf[:,0]-conf[:,1],np.ones(len(rows)),np.zeros(len(rows))


def compact(rows,pred):
    q=card(rows,pred)
    return {k:q[k] for k in ("total","right","wrong","abstain","unknown_accepted")}


def run():
    labels,splits=load_examples()
    previous=read_probe(splits)
    fresh=[tuple(s.split(" ",2)) for s in PROBE.splitlines()]
    prior={norm(q) for _,q in previous+[row for split in splits.values() for row in split]}
    assert len({norm(q) for _,_,q in fresh})==len(fresh)
    assert all(g in CATEGORIES and k in labels and norm(q) not in prior for g,k,q in fresh)
    train=splits["train"]; val=splits["val"]
    matrix=np.stack([vec(q) for _,q in train])
    y=np.array([labels.index(k) for k,_ in train])
    w=fit(matrix,y,len(labels),HIDDEN)
    models={"MLP":lambda rows:pool(rows,matrix,y,w)}
    for seed in (2026,2027,2028):
        model=train_dan(train,labels,seed)
        models[f"DAN_{seed}"]=lambda rows,m=model:dan_stats(m,rows)
    rules=rule_predictions(val)
    gates={k:calibrate(val,rules,stat(val),labels,False) for k,stat in models.items()}
    datasets={"validation":val,"frozen":splits["test"],"stress":previous,
              "independent_all":[(k,q) for _,k,q in fresh],
              **{f"independent_{g}":[(k,q) for grp,k,q in fresh if grp==g] for g in CATEGORIES}}
    cards={}
    for key,rows in datasets.items():
        rules=rule_predictions(rows)
        preds={"rules":rules}
        for name,stat in models.items():
            preds[name]=fallback(rules,stat(rows),labels,*gates[name])
        cards[key]={name:compact(rows,pred) for name,pred in preds.items()}
    return {"gates":gates,"scores":cards,"scope":"Only intent routing measured; outside-bank hint usefulness not measured."}


if __name__=="__main__":
    print(json.dumps(run(),indent=2,ensure_ascii=False))
