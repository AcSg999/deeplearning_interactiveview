"""Calibrate alternative fallbacks on v1 validation, then stress-test once.

The small synthetic stress set is not organic traffic. No model is installed in
the HTML based on this script. No exercise or student code is executed.
"""
from pathlib import Path
import json

import numpy as np
from train import ABSTAIN, HIDDEN, card, fit, forward, load_examples, norm, rule_predictions, softmax, vec


def read_probe(frozen):
    path = Path(__file__).with_name("selective-probe.tsv")
    rows = [tuple(line.split("\t", 1)) for line in path.read_text(encoding="utf-8").splitlines()]
    seen = {norm(q) for split in frozen.values() for _, q in split}
    for _, q in rows:
        key = norm(q)
        if key in seen:
            raise ValueError(f"Duplicate across evaluation splits: {q}")
        seen.add(key)
    return rows


def pool(rows, train_x, train_y, w):
    matrix = np.stack([vec(q) for _, q in rows])
    p = softmax(forward(matrix, w)[0])
    ranked = np.argsort(p, axis=1)[:, ::-1]
    best = ranked[:, 0]
    raw = np.take_along_axis(p, ranked, axis=1)
    sim = matrix @ train_x.T
    nearest = np.argsort(-sim, axis=1, kind="stable")[:, :3]
    agree = (train_y[nearest] == best[:, None]).sum(axis=1)
    return best, raw[:, 0], raw[:, 0] - raw[:, 1], sim.max(axis=1), agree


def fallback(baseline, stats, labels, cutoff, gap, lexical, support):
    top, conf, margin, similarity, agrees = stats
    return [
        labels[t] if r == ABSTAIN and c >= cutoff and m >= gap
        and v >= lexical and s >= support else r
        for r, t, c, m, v, s in zip(baseline, top, conf, margin, similarity, agrees)
    ]


def calibrate(rows, rules, stats, labels, require_support):
    baseline = card(rows, rules)
    options = []
    for cutoff in np.linspace(.2, .95, 16):
        for gap in (0, .08, .16, .24, .32):
            for lexical in ((.22, .35, .50) if require_support else (0,)):
                for support in ((2, 3) if require_support else (0,)):
                    gate = (float(cutoff), gap, lexical, support)
                    pred = fallback(rules, stats, labels, *gate)
                    v = card(rows, pred)
                    if v["wrong"] == baseline["wrong"] and v["right"] > baseline["right"]:
                        options.append((v["right"], sum(gate), gate))
    # No verified gain on validation: keep existing clarification path.
    return max(options)[-1] if options else (1.1, 0, 0, 0)


def report():
    labels, frozen = load_examples()
    probe = read_probe(frozen)
    if any(label not in labels for label, _ in probe):
        raise ValueError("Unexpected label")
    train = frozen["train"]
    train_x = np.stack([vec(q) for _, q in train])
    train_y = np.array([labels.index(k) for k, _ in train])
    w = fit(train_x, train_y, len(labels), HIDDEN)
    val = frozen["val"]
    val_rules = rule_predictions(val)
    val_stats = pool(val, train_x, train_y, w)
    # Complete all selection before reading or reporting probe predictions.
    gates = {label: calibrate(val, val_rules, val_stats, labels, support)
             for label, support in [("margin_only", False), ("with_support", True)]}
    output = {"gates": gates, "data": {}}
    for key, rows in [("validation", val), ("old_test", frozen["test"]), ("stress_probe", probe)]:
        rules = val_rules if key == "validation" else rule_predictions(rows)
        stats = val_stats if key == "validation" else pool(rows, train_x, train_y, w)
        cards = {"existing": card(rows, rules)}
        for k, gate in gates.items():
            pred = fallback(rules, stats, labels, *gate)
            cards[k] = card(rows, pred)
            cards[k]["new_answers"] = [
                {"label": label, "returned": proposed, "question": q}
                for (label, q), old, proposed in zip(rows, rules, pred) if old != proposed
            ]
        output["data"][key] = cards
    return output


if __name__ == "__main__":
    print(json.dumps(report(), ensure_ascii=False, indent=2))
