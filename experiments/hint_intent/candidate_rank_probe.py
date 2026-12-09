"""Developer-only contrastive prerequisite ranking, not a browser hint model."""
import hashlib
import itertools
import json
import re

import torch
from torch import nn
from torch.nn import functional as F

from draft_evidence_probe import draft, evidence, grams

# All authored for the probe; families and draft symbol sets stay in one split.
# A neutral request may target a sole finding; an exclusion never does.
SETS = {
    "train": {
        "gradient": ["why is grad None upstream", "chain rule breaks before this",
                     "which operation stopped backprop", "原来的输入没拿到梯度",
                     "loss 反传在哪被截断", "导数为什么传不到前面"],
        "optimizer": ["weights don't change despite step", "optimizer tracks another layer",
                      "step runs but my current coefficients stay put", "这一拍没有更新当前的模型",
                      "我是不是把旧的参数交给优化器了", "调用优化步层的权重不变"],
        "only_gradient": ["ignore the optimizer; give me a first check for backward",
                          "先不改优化器，只看为什么梯度没回来", "not asking about learning rate; is the path disconnected"],
        "only_optimizer": ["gradients are fine. why do parameter values not change",
                           "梯度部分先略过，只看优化器抓着谁", "leave backward out; which weights is step changing"],
        "neutral": ["what should i look at first", "帮我找到一个检查点", "跑完没有学到东西", "something is off in this training loop"],
        "clarify": ["roll back both snippets to yesterday", "how to descale a kettle", "帮我写整个训练器",
                    "两块都别展开", "neither issue is my question", "ignore both for now"],
    },
    "validation": {
        "gradient": ["will the derivative still reach the source tensor", "源头的值怎么没收到信号"],
        "optimizer": ["why is the object in forward untouched after a training iteration", "训练了半天调用的那个层还是原来的数"],
        "only_gradient": ["don't check step, tell me where the backward chain stops", "权重等会再说，这里先看反传走到了哪"],
        "only_optimizer": ["反传已经能跑通，但更新的不是我在用的层吗", "skip grad; check if the active model is actually enrolled"],
        "neutral": ["any one diagnostic suggestion for this loop", "我从哪里开始排查这份脚本"],
        "clarify": ["把梯度、参数的话题都放一边", "why is the audio in this player muted", "no hints on these two today"],
    },
    "test": {
        "gradient": ["the derivative disappears on its way back to the original node",
                     "损失算得出来，可求导的时候没沿原路径回去",
                     "the early value floats around without any derivative carried back"],
        "optimizer": ["the train step succeeds but the component that makes predictions is completely unchanged",
                      "重新创建过对象，预测用的是新的，训练却像在动别的东西",
                      "why is learning happening on a copy that my inference never touches"],
        "only_gradient": ["参数改不改先放放。我想知道误差信号为什么进不了上游",
                          "step isn't the question I am asking. trace the derivative up to the original value",
                          "Don't diagnose the stale parameter hypothesis; check if loss is connected to the source"],
        "only_optimizer": ["不缺导数。我关心的是哪一份实例被推进了一步",
                           "gradient presence is not my concern; which live object gets trained",
                           "the backward part can wait, but the actual model used at inference isn't learning"],
        "neutral": ["训练像原地踏步，仔细看一眼哪句值得先查",
                    "is there a single clue in what's on screen", "我不确定是梯度还是更新，先帮我缩小范围",
                    "something here is wired wrong; one check, please"],
        "clarify": ["能不能把界面的标题换成蓝色", "I don't want to check the gradient path or the optimizer",
                    "what optimizer would be ideal for a recipe recommender", "先别给那两个提示，我在问什么是向量归一化",
                    "I need an explanation of convolution padding, not this training loop", "把这段整体写完再贴给我"],
    },
}


def examples(groups, variant):
    rows = []
    for category, phrases in groups.items():
        for i, text in enumerate(phrases):
            for a, b in itertools.product((0, 1), repeat=2):
                code = draft(a, b, i, variant)
                available = evidence(code)
                assert available == (a, b)
                target = (1 if a else 0) if category.endswith("gradient") else (2 if b else 0) if category.endswith("optimizer") else (
                    (1 if a else 2) if a != b else 0) if category == "neutral" else 0
                rows.append((text, available, target))
    return rows


def lexical(q, available):
    # Conservative baseline: no inferred intent from an unrelated exact name.
    if re.search(r"别|略过|只|不缺|不关心|ignore|not |isn't|skip|leave|don't|wait", q.lower()):
        return 0
    words = (r"grad|backward|derivative|反传|梯度|导数",
             r"optimizer|\bstep\b|参数|权重|优化器")
    seen = [j for j, pat in enumerate(words, 1) if re.search(pat, q.lower())]
    return seen[0] if len(seen) == 1 and available[seen[0]-1] else 0


def vectors(rows, features):
    g = [grams(q) for q, _, _ in rows]
    x = torch.tensor([[float(k in z) for k in features] for z in g])
    a = torch.tensor([a for _, a, _ in rows], dtype=torch.bool)
    y = torch.tensor([y for _, _, y in rows], dtype=torch.long)
    return x, a, y


class Routers(nn.Module):
    def __init__(self, features, kind):
        super().__init__()
        self.kind = kind
        if kind == "fusion":
            self.net = nn.Sequential(nn.Linear(features+2, 28), nn.Tanh(), nn.Linear(28, 3))
        else:
            self.question = nn.Sequential(nn.Linear(features, 28), nn.Tanh(), nn.Linear(28, 12))
            self.candidate = nn.Sequential(nn.Linear(5, 16), nn.Tanh(), nn.Linear(16, 12))
            self.register_buffer("ids", torch.eye(3))

    def forward(self, q, available):
        if self.kind == "fusion":
            logits = self.net(torch.cat([q, available.float()], dim=-1))
        else:
            # Separate question and candidate encoders. The candidate receives
            # its fact type and the availability of both local facts, never
            # the gold label or a private code snippet.
            code = torch.cat([self.ids.expand(q.shape[0], -1, -1),
                              available.float().unsqueeze(1).expand(-1, 3, -1)], dim=-1)
            logits = 8 * torch.einsum("bi,bki->bk",
                                     F.normalize(self.question(q), dim=-1),
                                     F.normalize(self.candidate(code), dim=-1))
        return logits.masked_fill(~F.pad(available, (1, 0), value=True), -1e4)


def metric(pred, gold):
    return {key: int(value.sum()) for key, value in {
        "right": (pred == gold) & (gold != 0),
        "wrong": (pred != gold) & (pred != 0),
        "clarify_right": (pred == 0) & (gold == 0),
        "missed": (pred == 0) & (gold != 0),
    }.items()}


def predict(probs, gap):
    v, target = probs.topk(2, dim=1)
    return torch.where((v[:, 0]-v[:, 1]) >= gap, target[:, 0], 0)


def run():
    torch.set_num_threads(1)
    train, val, test = [examples(rows, i) for i, rows in enumerate(SETS.values())]
    qset = [{q.casefold() for q, _, _ in batch} for batch in (train, val, test)]
    assert all(not (a & b) for a, b in itertools.combinations(qset, 2))
    feats = sorted({k for q, _, _ in train for k in grams(q)})
    tr, dv, te = [vectors(batch, feats) for batch in (train, val, test)]
    output = {"counts": [len(x) for x in (train, val, test)],
              "families": [len(s) for s in qset],
              "test_answerable": int(te[2].ne(0).sum()),
              "test_sha256": hashlib.sha256(json.dumps(test, ensure_ascii=False).encode()).hexdigest(),
              "lexical": metric(torch.tensor([lexical(q, a) for q, a, _ in test]), te[2]),
              "models": {}}
    for kind, seed in itertools.product(("fusion", "dual"), (219, 233, 271)):
        torch.manual_seed(seed)
        net = Routers(len(feats), kind)
        opt = torch.optim.AdamW(net.parameters(), lr=.013, weight_decay=.075)
        weights = tr[2].bincount().float().pow(-.5)
        for _ in range(145):
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(net(*tr[:2]), tr[2], weight=weights).backward()
            opt.step()
        with torch.no_grad():
            pv, pt = [net(*b[:2]).softmax(dim=1) for b in (dv, te)]
        def grade(gap):
            s = metric(predict(pv, gap), dv[2])
            return (-s["wrong"],s["right"],s["clarify_right"],gap)
        gap = max((0.,.1,.2,.3,.4,.5,.6,.7,.8,.85,.9,.95,.98,1.01), key=grade)
        pred = predict(pt, gap)
        offered = torch.where(pred==0,True,te[1].gather(1,(pred-1).clamp_min(0).unsqueeze(1)).squeeze(1))
        assert offered.all(), "unproved candidate must never be hinted"
        output["models"][f"{kind}/{seed}"] = {"gap": gap,
            "validation": metric(predict(pv, gap), dv[2]), "test": metric(pred, te[2]),
            "uncalibrated_test": metric(predict(pt, 0), te[2]),
            "params":sum(x.numel() for x in net.parameters())}
    print(json.dumps(output, indent=2))

if __name__ == "__main__":
    run()
