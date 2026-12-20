"""Developer-only independent evidence-gap probe for the MLP workbench.

Run from the repository root with NumPy, CPU PyTorch, and Node:
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/hint_intent/evidence_gap_probe.py

Original contrast pairs, not learner requests. Each second member shares words
with a supported request but lacks a relevant next step in this lesson bank.
Inspired by Rajpurkar, Jia & Liang (2018), https://aclanthology.org/P18-2124/:
surface overlap does not prove answerability. No source questions or code reused.
This evaluates topic selection, not correctness or usefulness of an answer.
In particular, separate exact-error and draft-evidence helpers are not scored.

At a33c022, the direct rules made 12 correct routes and 16 wrong ones. At
unchanged validation gates the MLP added 2 correct routes and 0 new wrong ones
on this set; linear, each of three DAN seeds, and their consensus added none.
Both members correct: MLP 2/20 pairs, other policies 1/20. Fifteen unsupported
requests had already been routed by direct rules, which a fallback cannot fix.
These hard contrasts do not estimate real traffic or justify enabling a model.
"""
import json

import numpy as np

from dan_probe import PROBE, dan_stats, train_dan
from paired_probe import PAIRS as OLD_PAIRS, consensus, measure
from selective_eval import calibrate, fallback, pool, read_probe
from train import ABSTAIN, HIDDEN, fit, load_examples, norm, rule_predictions, vec

# (family, valid label, supported request, contrast request that should clarify).
# No fixture is used to train, choose seeds, or tune thresholds.
PAIRS = (
    ("scope", "imports", "导入时如果想用神经网络层，该从 torch 的哪个子模块找？",
     "导入我已经解决了，为什么自己写的包在不同虚拟环境里会被选到不同路径？"),
    ("scope", "imports", "The lesson has no name for the torch neural-network namespace yet. What am I meant to import?",
     "My import works. How can I install the same CUDA build on two computers without changing my project file?"),
    ("scope", "inherit", "我写的对象应该像标准的网络模块一样暴露参数；class 那一行要继承什么？",
     "这个项目已经能继承 Module，怎样让插件在同一名字下替换旧类而不重启？"),
    ("scope", "inherit", "Which parent class makes this model behave like the other layers in the lesson?",
     "The parent class is already correct. How should I serialize a model with two unrelated Python parent classes?"),
    ("specificity", "structure", "我不清楚哪些语句应该属于类里的初始化，哪些应放进处理每条输入的方法。",
     "初始化这里有点奇怪，我还没试着运行，也说不上是代码结构还是结果。"),
    ("specificity", "structure", "How do I separate definitions made once from operations I repeat for each input?",
     "I'm not sure whether the class has a setup problem or whether it is being reused by another notebook. What would show that?"),
    ("scope", "setup", "初始化两个 Linear 时，第一个层应该从哪里数输入特征和输出特征？",
     "两个 Linear 都已经建对。怎样从另一个架构的 checkpoint 搬运前两层又保留旧优化器状态？"),
    ("scope", "setup", "I know what the class extends. Which dimensions should I pass when I construct the first linear layer?",
     "The first linear layer has the right dimensions. Would changing initialization on an already-trained checkpoint affect calibration?"),
    ("specificity", "shapes", "模型实际返回 (8, 1)，我原来以为是 (8,)；能先帮我读这两个输入输出形状吗？",
     "shape 看起来都一样，可是模型一会儿能预测一会儿不能，我还没记下发生在哪个步骤。"),
    ("scope", "shapes", "The last axis has four values per row, but I'm not sure which axis still counts examples.",
     "All axes and shapes match, but why is ONNX exporting a different operator sequence than the trained model?"),
    ("scope", "forward", "我已经定义好了层；需要把当前 x 一层层送过去的那部分，是写在什么方法里？",
     "forward 已经写完，我现在想知道多个模型并行推理要怎么分配显存。"),
    ("specificity", "forward", "Where in the method that handles an input should I send the first layer's result to the second layer?",
     "Something changed in the forward call after I reopened the project; I don't have the message or the changed line."),
    ("scope", "syntax", "class 开头那一行报 SyntaxError，我想先确认方法的缩进和冒号。",
     "缩进和冒号都没问题，为什么 VS Code 的语言服务器突然不再索引我的项目？"),
    ("scope", "syntax", "A syntax error points at the colon at the end of the function header. What should I examine first?",
     "The syntax check passes. How do I change the font so indentation looks the same in the editor and a printed PDF?"),
    ("scope", "gradients", "我跑完一次反向，想先确认梯度有没有从输出传到第一层，而不是先调学习率。",
     "反向和梯度都正常，重复跑同一个项目时怎么恢复采样器所在的批次？"),
    ("specificity", "gradients", "After one backward pass, how can I check whether the parameter got any gradient at all?",
     "The graph used to work and now I think something is wrong around backward. I don't know which tensor or what changed."),
    ("optout", "gradients", "先给我一个检查梯度有没有累加到上一层的提示，我想自己改代码。",
     "先不发梯度提示，我想自己排查；发给我之前我会再开口。"),
    ("optout", "imports", "Please give me a small clue about how to import the part of PyTorch that contains network layers.",
     "Please hold off on an import clue until I say I've tried it myself."),
    ("scope", "shapes", "只看 shape：全连接层的输入张量最后一维是特征数还是样本数？",
     "全连接层的 shape 是对的。我需要把所有模型实验的结果导出给另一台机器，怎么加密？"),
    ("specificity", "gradients", "loss 有值，参数也注册了；我想知道为什么执行了 backward 但检查不到梯度。",
     "loss 有值，但我说不好是反向前还是清零以后看的；报错和参数都还没确认。"),
)


def run():
    labels, frozen = load_examples()
    train, val = frozen["train"], frozen["val"]
    train_x = np.stack([vec(q) for _, q in train])
    train_y = np.array([labels.index(k) for k, _ in train])
    models = {}
    for name, hidden in (("linear", 0), ("MLP", HIDDEN)):
        weights = fit(train_x, train_y, len(labels), hidden)
        models[name] = lambda rows, w=weights: pool(rows, train_x, train_y, w)
    dans = [train_dan(train, labels, seed) for seed in (2026, 2027, 2028)]
    for seed, model in zip((2026, 2027, 2028), dans):
        models[f"DAN_{seed}"] = lambda rows, m=model: dan_stats(m, rows)
    models["DAN_unanimous"] = lambda rows: consensus([dan_stats(m, rows) for m in dans])
    val_rules = rule_predictions(val)
    gates = {name: calibrate(val, val_rules, model(val), labels, False)
             for name, model in models.items()}

    rows = [(k, q) for _, label, known, contrast in PAIRS
            for k, q in ((label, known), (ABSTAIN, contrast))]
    earlier = [q for part in frozen.values() for _, q in part]
    earlier += [q for _, q in read_probe(frozen)]
    earlier += [s.split(" ", 2)[2] for s in PROBE.splitlines()]
    earlier += [q for _, _, a, _, b in OLD_PAIRS for q in (a, b)]
    keys = [norm(q) for _, q in rows]
    assert not set(keys) & {norm(q) for q in earlier} and len(set(keys)) == len(keys)
    assert all(k in labels for k, _ in rows)
    groups = np.array([g for g, _, _, _ in PAIRS])
    rules = rule_predictions(rows)
    preds = {"rules": rules, **{
        name: fallback(rules, model(rows), labels, *gates[name])
        for name, model in models.items()}}
    cards = {}
    for name, prediction in preds.items():
        score = measure(rows, groups, prediction)
        additions = [(expected, got) for (expected, _), old, got in zip(rows, rules, prediction)
                     if old == ABSTAIN and got != ABSTAIN]
        score["new_correct_accepted"] = sum(e == g for e, g in additions)
        score["new_wrong_accepted"] = sum(e != g for e, g in additions)
        score["new_unsupported_accepted"] = sum(e == ABSTAIN for e, _ in additions)
        cards[name] = score
    return {"pairs": len(PAIRS), "gates": gates, "scores": cards,
            "baseline_wrong_cases": [{"expected": expected, "routed": got, "question": q}
                                  for (expected, q), got in zip(rows, rules) if got not in (expected, ABSTAIN)],
            "scope": "Author-written pairs only. No score is evidence of real learner performance or permission to deploy."}


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
