"""Developer-only behavioral holdout for offline hint routing.

Run at repository root:
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/hint_intent/paired_probe.py

Original author-written paired inputs, not learner traffic. They are read only
after selecting all gates on the existing validation set. No runtime model.
"""
import json
import numpy as np

from dan_probe import PROBE, dan_stats, train_dan
from selective_eval import calibrate, fallback, pool, read_probe
from train import ABSTAIN, HIDDEN, card, fit, load_examples, norm, rule_predictions, vec

# The prefix alone can be nearly identical while the task changes. For an
# invariant pair, a distracting context should not change the desired next hint.
# Inspired by Ribeiro et al. (2020), ACL 2020, behavioral testing; no code/data copied.
PAIRS = (
    ("optout", "imports", "The cell doesn't recognize torch.nn; can you point me to the import?",
     ABSTAIN, "The cell doesn't recognize torch.nn; don't give me an import hint yet."),
    ("optout", "inherit", "在这个 MLP 里我不知道 class 后面接哪个父类，给个线索。",
     ABSTAIN, "在这个 MLP 里我不知道 class 后面接哪个父类，先别给线索。"),
    ("optout", "gradients", "I wrote backward already. Give me a clue about why the parameter gradient is missing.",
     ABSTAIN, "I wrote backward already. Don't give me a clue about why the parameter gradient is missing."),
    ("optout", "shapes", "前向时 batch 溜到了最后一维，能给一点判断 shape 的提示吗？",
     ABSTAIN, "前向时 batch 溜到了最后一维，暂时不要给判断 shape 的提示。"),
    ("switch", "imports", "The import and the base class are both confusing; first help me with the import.",
     "inherit", "The import and the base class are both confusing; first help me with the base class."),
    ("switch", "forward", "先不看梯度。每次给一份输入，哪块方法负责把层串起来？",
     "gradients", "先不看前向。每次给一个 loss，为什么没有梯度回到第一层？"),
    ("switch", "setup", "线性层这里我知道要用哪个名字，但不确定怎么在初始化里设置输入、输出宽度。",
     "shapes", "线性层这里我知道初始化写法，但不确定进来的张量最后一维有多宽。"),
    ("switch", "syntax", "The class header is fine; the editor points to a stray closing parenthesis. What should I check?",
     "inherit", "The closing parenthesis is fine; what parent belongs in the class header?"),
    ("mixed", "shapes", "I need the tensor's feature dimension first; I can look at the missing gradient afterward.",
     ABSTAIN, "I need the tensor's feature dimension and the missing gradient; I haven't picked which to tackle first."),
    ("mixed", "imports", "我先查库的引入，等跑起来再管模型继承。库怎么引进来？",
     ABSTAIN, "我在库的引入和模型继承两处都卡住了，先从哪个查我也没想好。"),
    ("outside", "gradients", "The optimizer updates nothing: how do I check whether gradients reached this layer?",
     ABSTAIN, "The optimizer updates normally: how do I resume its scheduler after restoring a checkpoint?"),
    ("outside", "shapes", "Reopening the notebook, I get an unexpected extra axis after flatten. How should I read its shape?",
     ABSTAIN, "Reopening the notebook, I get a different shuffle despite setting the same seed. How should I track the RNG?"),
    ("invariant", "forward", "哪一个方法会在每次喂一个批次时被调用，把输入按那些层的顺序传过去？",
     "forward", "Even if there are no trainable layers, which method is called for each input batch to finish the forward pass?"),
    ("invariant", "structure", "脚本里该先定义一个类还是写方法？哪些动作只做一次，哪些按输入再做？",
     "structure", "Before filling in any PyTorch calls, where should I separate one-time construction from the per-input method?"),
)

def consensus(stats):
    top = np.stack([s[0] for s in stats])
    unanimous = (top == top[0]).all(axis=0)
    return (top[0], np.where(unanimous, np.min([s[1] for s in stats], axis=0), -1.),
            np.min([s[2] for s in stats], axis=0), stats[0][3], stats[0][4])


def measure(rows, groups, pred):
    score = card(rows, pred)
    pairs = np.array([p == label for p, (label, _) in zip(pred, rows)]).reshape(-1, 2)
    incorrect = np.array([p != ABSTAIN and p != label for p, (label, _) in zip(pred, rows)]).reshape(-1, 2)
    return {k:score[k] for k in ("right", "wrong", "abstain", "unknown_accepted")} | {
        "both_correct": int(pairs.all(axis=1).sum()),
        "pairs_with_wrong_route": int(incorrect.any(axis=1).sum()),
        "by_group": {group: {"both_correct": int(pairs[groups == group].all(axis=1).sum()),
                             "pairs_with_wrong_route": int(incorrect[groups == group].any(axis=1).sum()),
                             "pairs": int((groups == group).sum())}
                     for group in dict.fromkeys(groups)}
    }


def run():
    labels, frozen = load_examples()
    train, val = frozen["train"], frozen["val"]
    X = np.stack([vec(q) for _, q in train])
    y = np.array([labels.index(k) for k, _ in train])
    weights = fit(X, y, len(labels), HIDDEN)
    challengers = {f"DAN_{seed}": train_dan(train, labels, seed) for seed in (2026, 2027, 2028)}

    def all_stats(rows):
        dan = {name: dan_stats(m, rows) for name, m in challengers.items()}
        return {"MLP": pool(rows, X, y, weights), **dan, "DAN_unanimous": consensus(list(dan.values()))}

    val_rules = rule_predictions(val)
    gates = {k: calibrate(val, val_rules, s, labels, False) for k, s in all_stats(val).items()}
    previous = list(read_probe(frozen)) + [tuple(s.split(" ", 2)[1:]) for s in PROBE.splitlines()]
    prior = {norm(q) for _, q in previous + [r for rows in frozen.values() for r in rows]}
    rows = [(label, q) for _, a, qa, b, qb in PAIRS for label, q in ((a, qa), (b, qb))]
    keys = [norm(q) for _, q in rows]
    assert not prior.intersection(keys) and len(set(keys)) == len(keys)
    assert all(label in labels for label, _ in rows)
    groups = np.array([p[0] for p in PAIRS])
    rules = rule_predictions(rows)
    pred = {"rules": rules, **{k: fallback(rules, s, labels, *gates[k]) for k, s in all_stats(rows).items()}}
    return {"pairs": len(PAIRS), "gates": gates,
            "scores": {k: measure(rows, groups, v) for k, v in pred.items()},
            "scope": "Small author-written behavioral holdout; not a learner outcome or a deployment gate."}


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
