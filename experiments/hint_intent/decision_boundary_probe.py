"""Held-out diagnostic for answerable requests and lookalikes in MLP.

Run: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python experiments/hint_intent/decision_boundary_probe.py

All contrast pairs are newly authored. No user data, no copied corpus, and
no new weights in the application. Frozen training, seeds and validation from
the older experiment compare routing, not the correctness of a generated hint.
Adapted as an evaluation idea (not code) from Geifman and El-Yaniv, ICML 2019:
https://proceedings.mlr.press/v97/geifman19a.html

Initial run (HTML 31d643d; 16 answerable/not-answerable pairs):
- Direct rules emitted 9 correct and 11 incorrect routes; all 11 errors
  were on out-of-scope lookalikes. The other 12 requests got no route.
- MLP and unanimous DAN each added 1 correct route after rule abstention,
  without new errors. Neither removes any of the existing 11 wrong routes.
- One single DAN seed added a mistake; the other two and linear added none.
- This is deliberately adversarial, authors' intent labels, not a traffic
  estimate. Do not tune on these pairs or enable a model based on this result.
"""
import json

import evidence_gap_probe as base

OLD = base.PAIRS
PAIRS = (
    ("request", "imports", "我还没导入网络层所在的模块。在 MLP 里有哪些 torch 的子模块值得先看？",
     "我已经知道网络层从哪里导入了；换到另一个 Notebook 后为什么包版本跟终端打印的不一样？"),
    ("request", "imports", "I need the torch submodule that groups the neural network layers, not the optimizer. Where do I look?",
     "Importing the submodule works, but Linux sometimes loads an older wheel. Which file would show that?"),
    ("request", "inherit", "先提示一下我应该让这个 MLP 类继承哪个父类，才能用 PyTorch 按层管理参数。",
     "我已经写了父类，为什么把同一个父类定义复制到两个文件后，isinstance 的结果会不同？"),
    ("request", "structure", "类的定义和单次调用我总搞混。层在创建模型时定义，还是每输入一批就定义一次？",
     "这个类的结构和 forward 都交卷了。我想给类生成带目录的文档，应该用哪个工具？"),
    ("request", "setup", "输入是每条四个特征。我想先确定 class 里构造第一个 Linear 要按什么顺序填写宽度。",
     "第一个 Linear 的参数设置是对的；存了 checkpoint，怎么让同一层的两个旧版本共存？"),
    ("request", "forward", "The layers have already been declared. Where do I thread an actual x through them in the MLP?",
     "The forward method runs. How do I use the same model object safely across two worker processes?"),
    ("request", "shapes", "输出实际是 [32, 5]，我把 32 当成了类别。能先解释两个轴谁是样本谁是类别？",
     "输出 shape 是 [32, 5]，没错。为什么多机同步后预测结果仍和一台机器不一样？"),
    ("request", "gradients", "运行完一次 backward，我要检查第一层权重到底有没有收到梯度，不要告诉我完整代码。",
     "梯度这边已经正常。我想知道合并 GPU 作业时，如何保存并恢复 Python 和 NumPy 的随机状态。"),
    ("request", "syntax", "A SyntaxError points to the class header. Which punctuation should I inspect before changing the network?",
     "No syntax error now. Why would an external formatter agree to format a file but leave unexpected line breaks?"),
    ("missing evidence", "shapes", "Before the classifier, x prints torch.Size([8, 4]); which dimension tells me the number of features?",
     "The model result feels off. I haven't recorded any sizes, values, or the error, so where should I start looking?"),
    ("missing evidence", "gradients", "After loss.backward, what observation on the first layer tells me whether the gradient reached it?",
     "Neither the loss nor the tensor is in front of me right now. Something went wrong in my notebook, but I don't know at which step."),
    ("missing evidence", "forward", "forward 里我想逐层处理一个 x，已经写好了两层，第一层的结果接下来怎么传？只给方向。",
     "我不是在问结果怎么传给下一层。运行会偶尔停，但我还没记录是被系统杀掉还是自己退出。"),
    ("source text vs ask", "syntax", "我的 Python 在 def 那一行指出语法错，我应该先查函数头哪两个符号？",
     "我把别人贴的 def 语法错误当作例子；我的问题是怎么保留旧版本的系统配置。"),
    ("source text vs ask", "imports", "I have not imported the layers namespace. Which part of torch should I inspect?",
     "Someone said 'import the layers namespace' in a tutorial; that works here. Can the lab package be mirrored for an air-gapped server?"),
    ("source text vs ask", "gradients", "目标是对照反传前后：应该观察哪个属性来确定权重已经有梯度？",
     "日志里举过梯度不存在的例子，但这里梯度是有的；我想知道怎么比较两个独立运行的耗时。"),
    ("source text vs ask", "inherit", "I need one clue about which PyTorch parent class exposes the child layers as modules.",
     "The parent class is not my question. How can I document differences across two alternative license files bundled with a library?"),
)

if __name__ == "__main__":
    observed = {base.norm(s) for _, _, a, b in PAIRS for s in (a, b)}
    old = {base.norm(s) for _, _, a, b in OLD for s in (a, b)}
    assert len(observed) == (2 * len(PAIRS)) and not observed & old
    base.PAIRS = PAIRS
    result = base.run()
    print(json.dumps(result, ensure_ascii=False, indent=2))
