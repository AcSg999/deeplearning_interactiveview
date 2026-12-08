"""Validation-only model veto, no deployment. Requires NumPy, Node, CPU PyTorch.

Run from repository root: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    python experiments/hint_intent/veto_probe.py

Fresh author-written contrast pairs, not learner data. The purpose is to test
whether a fixed classifier can safely suppress a confidently wrong topic cue.
A veto can only turn a rule decision into clarification: never route to a
different topic and never provide a hint where rules would not. Model score is
not evidence of actual correctness under unfamiliar wording.
"""
from itertools import product
import json

import numpy as np

from dan_probe import PROBE, dan_stats, train_dan
from decision_boundary_probe import PAIRS as BOUNDARY
from evidence_gap_probe import PAIRS as GAP
from paired_probe import PAIRS as SEMANTIC, consensus
from selective_eval import pool, read_probe
from train import ABSTAIN, HIDDEN, card, fit, load_examples, norm, rule_predictions, vec

# Each negative retains conspicuous domain vocabulary but asks for something else.
# These pairs, thresholds grid and success criteria were fixed before scoring.
PAIRS = (
    ("imports", "我对 import 有个小问题。神经网络层在 torch 的哪个子模块？",
     "import torch 已经成功。我现在想看的是包下载了多少 MB，而不是怎么引入网络层。"),
    ("imports", "What should I import to get the layers namespace for this exercise? Just the name of the submodule family.",
     "In the shell command, should I put the word import in the filename? It's for my notes, not a PyTorch question."),
    ("inherit", "父类这一行不知道填什么：怎么让我的 MLP 被框架识别为一个模块？",
     "父类没问题，代码也跑通了。我是在给仓库重新命名，parent class 只是提交说明的一部分。"),
    ("inherit", "Which base class should a hand-written neural network extend so the layers count as children?",
     "The base class works in training. I'd like to see the license of the textbook example, not a different class."),
    ("structure", "我会写 Python 函数，但这题还没开始：模型结构要放在类里，还是写成几个分开的函数？",
     "模型结构是我故意改的。我现在只想知道学校机房有没有提供图表软件来画它。"),
    ("setup", "创建模型的时候第一层要选几个输入神经元？数据给的是每条七个特征。",
     "我已经算过第一层有几个神经元了；要比较不同网页上同一行代码的字体大小，有什么办法？"),
    ("setup", "Once I know the four feature inputs, do I choose the first Linear layer's fan-in in the constructor?",
     "The Linear layer is correct. I'm changing what I write in my lab notebook: should I report GPU peak memory in MiB or MB?"),
    ("forward", "forward 里先得到 h1，我下一步要把 h1 交给第二层还是把原来的 x 交进去？",
     "forward 和第二层都有结果。我想看明天什么时候能借到实验室，不是问怎么把数据传过去。"),
    ("forward", "The first layer is ready. Where do I transform its result before handing it to the next layer?",
     "The forward pass is already correct. How do I decide whether the Git branch should include a notebook checkpoint file?"),
    ("shapes", "输出维度看起来是 [16, 3]，我分不清哪一轴是样本，哪一轴是三个类别。",
     "这个输出维度的是教材里的旧例子。真正的问题是能不能把三个系列的曲线放在一页打印。"),
    ("shapes", "For the predicted tensor the axes read [8, 3]. Which number tells me how many examples came back?",
     "The dimensions on the screen are right. My problem is that Chrome crops the chart when I print to PDF."),
    ("gradients", "我做完 loss.backward，想检查一个隐藏层有没有收到梯度，但不想直接看答案。",
     "loss.backward 正常。我先想知道远程训练机器为什么要分别显示 local time 和 UTC。"),
    ("gradients", "How can I check whether this first layer's weight received a gradient before zeroing it?",
     "The gradients look right. I'm asking how to clean out old run folders without removing the reports."),
    ("syntax", "Python 把箭头指到 def 那一行的末端。是先检查括号和冒号，还是先查 tensor 的维度？",
     "def 那一行是我故意在幻灯片里截短的。只想问怎样设置投影画面的宽高比，不需要语法提示。"),
    ("syntax", "The interpreter highlights the last token of my class header. What should I inspect before I change the math?",
     "The syntax error in that old issue was fixed. In a new issue, can I attach a diagram without uploading the source file?"),
    ("gradients", "参数没更新。我想先确认 backward 后实际有梯度，还是 update 那一步根本没执行。",
     "更新代码之前别给提示。我先把这段运行记录和实验报告的时间戳核对一下。"),
)


def veto(rules, stats, labels, confidence, margin):
    ids, probs, gaps = stats[:3]
    return [
        ABSTAIN if r != ABSTAIN and labels[int(i)] != r and p >= confidence and g >= margin else r
        for r, i, p, g in zip(rules, ids, probs, gaps)
    ]


def choose(rows, rules, stats, labels):
    baseline = card(rows, rules)
    best = (baseline["wrong"], 1.01, 1.01)
    for c, m in product((.45,.55,.65,.75,.85,.95,1.01), (.08,.15,.25,.40,.60,1.01)):
        s = card(rows, veto(rules, stats, labels, c, m))
        if s["right"] != baseline["right"] or s["wrong"] >= baseline["wrong"]:
            continue
        if (s["wrong"], -c, -m) < (best[0], -best[1], -best[2]):
            best = (s["wrong"], c, m)
    return best[1:]


def report(rows, rules, prediction, pairs=False):
    x = card(rows, prediction)
    dropped = [(want, got) for (want, _), got, out in zip(rows, rules, prediction)
               if got != ABSTAIN and out == ABSTAIN]
    assert all(out in (r, ABSTAIN) for r, out in zip(rules, prediction))
    result = {k: x[k] for k in ("right","wrong","abstain","unknown_accepted")}
    result["vetoed_right"] = sum(w == g for w, g in dropped)
    result["vetoed_wrong"] = sum(w != g for w, g in dropped)
    if pairs:
        ok=[out==want for (want,_),out in zip(rows,prediction)]
        result["pair_pass"] = sum(left and right for left,right in zip(ok[::2],ok[1::2]))
    return result


def run():
    labels,splits = load_examples()
    train, val = splits["train"],splits["val"]
    rows=[(k,v) for label,yes,no in PAIRS for k,v in ((label,yes),(ABSTAIN,no))]
    prior=[q for split in splits.values() for _,q in split]+[q for _,q in read_probe(splits)]
    prior += [s.split(" ",2)[2] for s in PROBE.splitlines()]
    prior += [q for _,_,yes,no in (*BOUNDARY,*GAP) for q in (yes,no)]
    prior += [q for _,_,yes,_,no in SEMANTIC for q in (yes,no)]
    keys=[norm(q) for _,q in rows]
    assert len(set(keys))==len(keys) and not set(keys)&{norm(q) for q in prior}
    x=np.stack([vec(q) for _,q in train])
    y=np.array([labels.index(k) for k,_ in train])
    model=fit(x,y,len(labels),HIDDEN)
    models={f"DAN{seed}":train_dan(train,labels,seed) for seed in (2026,2027,2028)}
    def stats(rows):
        d={name:dan_stats(m,rows) for name,m in models.items()}
        return {"MLP":pool(rows,x,y,model),**d,"DAN consensus":consensus(list(d.values()))}
    val_rule=rule_predictions(val);val_stats=stats(val)
    gates={k:choose(val,val_rule,s,labels) for k,s in val_stats.items()}
    result={"validation_rules":report(val,val_rule,val_rule),"gates":gates,"frozen_contrasts":len(PAIRS)}
    for key,data,pairs in (("new_probe",rows,True),("old_test",splits["test"],False)):
        rule=rule_predictions(data)
        result[key]={"rules":report(data,rule,rule,pairs),**{
            name:report(data,rule,veto(rule,s,labels,*gates[name]),pairs) for name,s in stats(data).items()}}
    return result


if __name__=="__main__":
    print(json.dumps(run(),ensure_ascii=False,indent=2))
