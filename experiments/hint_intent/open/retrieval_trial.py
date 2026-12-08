"""Prototype only: rank author-written clues, then require local syntax evidence."""
import argparse
import ast
import collections
import dataclasses
import json
import math
from pathlib import Path
import re
import statistics
import time


@dataclasses.dataclass(frozen=True)
class Card:
    id: str
    text: str
    operators: frozenset
    next_check: str


def card(id, text, operators, next_check):
    return Card(id, text, frozenset(operators.split()), next_check)


CARDS = (
    card("axis-order", "permute transpose tensor dimension reorder axis axes channel order height width nhwc nchw layout 换轴 通道 维度 顺序 调换 轴 布局 特征图",
         "transpose permute", "Label the axes immediately before and after this call. Compare their order to the consumer's expected layout; element count is not sufficient."),
    card("model-mode", "eval train validation prediction predictions batch composition batchnorm dropout other examples running statistics 验证 推理 批 预测 其他样本 统计",
         "train eval", "Check this module's training flag immediately before the forward call; this mode switch does not establish which flag was active at a later call."),
    card("scores-probabilities", "classification loss class scores logits probability probabilities softmax normalizing criterion 分类 类别 损失 概率 归一化",
         "softmax log_softmax", "Check what the loss expects at its input: raw scores or log probabilities. This call appears to transform the scores; the criterion's type is not inferred."),
    card("scalar-extraction", "item ordinary number scalar python float integer objective no backward converted value 数字 标量 普通数 转成",
         "item tolist", "Check the type on this line. If the receiver is a Tensor and this call returned a Python value, trace whether that value is used only for reporting or to construct the loss."),
    card("gradient-detach", "detach gradient grad backward graph disconnected encoder tracking autograd 梯度 图断开 反传 编码器",
         "detach detach_", "If the receiver is a Tensor, check requires_grad immediately before and after this call, then confirm which result was fed to the next layer."),
    card("gradient-clearing", "zero_grad gradient accumulated accumulation optimizer multiple batches reset clear 梯度 累积 清零 优化器 多批",
         "zero_grad", "Locate this reset relative to backward for consecutive batches. Observe whether it is inside the same repeated pass as the backward calls."),
)


def tokens(s):
    """Author-written English API tokens and overlapping Han bigrams; no vendored tokenizer."""
    words = []
    for chunk in re.findall(r"[a-z][a-z0-9_]*|[\u3400-\u9fff]+", s.lower()):
        if re.fullmatch(r"[\u3400-\u9fff]+", chunk):
            words.extend(chunk[i:i+2] for i in range(len(chunk)-1))
        else:
            words.append(chunk)
    return words


BODY = {c.id: collections.Counter(tokens(c.text)) for c in CARDS}
AVG = statistics.mean(sum(v.values()) for v in BODY.values())
DF = collections.Counter(k for v in BODY.values() for k in v)


def bm25(q, c, k=1.2, b=.65):
    bag = BODY[c.id]
    norm = k*(1-b+b*sum(bag.values())/AVG)
    return sum(math.log1p((len(CARDS)-DF[w]+.5)/(DF[w]+.5))*bag[w]*(k+1)/(bag[w]+norm)
               for w in q if w in bag)


def syntax(code):
    """Observe attribute-call sites in a single straight-line top-level region only."""
    if len(code) > 16000:
        return {}
    try:
        body = ast.parse(code).body
    except (ValueError, SyntaxError, RecursionError):
        return {}
    result = collections.defaultdict(list)
    simple = (ast.Assign, ast.AnnAssign, ast.Expr, ast.Import, ast.ImportFrom)
    if any(not isinstance(statement, simple) for statement in body):
        return {}
    # Only the statement's outer call. Do not traverse nested expressions,
    # callbacks, lambdas or functions, or assume the receiver's runtime type.
    for st in body:
        call = getattr(st, "value", None)
        if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                and isinstance(call.func.value, ast.Name)):
            result[call.func.attr].append(call.lineno)
    return result


_SCOPE = re.compile(r"\b(weather forecast|track meet|exchange rate)\b|天气预报|汇率", re.I)
_UNSURE = re.compile(r"\b(?:not asking about|both confusing|two (?:different )?issues)\b|两个都不懂", re.I)


def predict(question, code, variant):
    if _SCOPE.search(question):
        return {"kind": "decline"}
    if _UNSURE.search(question):
        return {"kind": "clarify", "reason": "multiple/evidently excluded premises"}
    q = set(tokens(question))
    hits = syntax(code)
    ranked = []
    for c in CARDS:
        overlap = q & BODY[c.id].keys()
        score = float(len(overlap)) if variant == "overlap" else bm25(q, c)
        lines = sorted(line for op in c.operators for line in hits.get(op, ()))
        if variant == "evidence" and len(lines) != 1:
            continue
        if score >= (2 if variant == "overlap" else 1.45):
            ranked.append((score, c.id, lines, c))
    ranked.sort(reverse=True)
    if not ranked or len(ranked) > 1 and ranked[0][0] - ranked[1][0] < .75:
        return {"kind": "clarify", "reason": "insufficient or competing evidence"}
    _, id, lines, c = ranked[0]
    result = {"kind": "answer", "id": id}
    if len(lines) == 1:
        result.update(line=lines[0], next_check=c.next_check)
    return result


def evaluate(path, repeats=20):
    cases = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    results = {}
    for variant in ("overlap", "bm25", "evidence"):
        rows, counts, samples = [], collections.Counter(), []
        for case in cases:
            q, code = case["question"], case["code"]
            for _ in range(repeats):
                start = time.perf_counter_ns()
                response = predict(q, code, variant)
                samples.append(time.perf_counter_ns()-start)
            k = response["kind"]
            if k == "answer":
                ok = response["id"] == case.get("expected") and response.get("line") == case.get("line")
                outcome = "grounded" if ok else "unsupported"
            else:
                outcome = "correct_abstention" if k == case["kind"] else "unanswered"
            counts[outcome] += 1
            rows.append({"case": case["case"], "outcome": outcome, **response})
        results[variant] = {"counts": dict(counts), "median_us": round(statistics.median(samples)/1000, 1), "rows": rows}
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cases", type=Path, default=Path(__file__).with_name("retrieval_cases.jsonl"))
    args = cli.parse_args()
    print(json.dumps(evaluate(args.cases), indent=2, ensure_ascii=False))
