"""Local NNlab runner. Learner code is parsed, never executed as Python."""
import argparse
import ast
import json
import re
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock, Timer
from urllib.parse import urlsplit

import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
LOCK = Lock()
LIMIT = 16_384
NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,31}\Z")
MODEL_NAMES = {"mlp": "TinyMLP", "cnn": "TinyCNN", "resnet": "BasicBlock", "densenet": "DenseBlock", "rnn": "StackedBiRNN"}


class LessonError(ValueError):
    def __init__(self, message, line=None, hint=None):
        super().__init__(message)
        self.line = line
        self.hint = hint


def need(condition, node, message, hint=None):
    if not condition:
        raise LessonError(message, getattr(node, "lineno", None), hint)


def path(node):
    if isinstance(node, ast.Name):
        return (node.id,)
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        return (node.value.id, node.attr)
    return ()


def parse_model(source, lesson="mlp"):
    """Translate a bounded, lesson-specific subset into tensor operations."""
    if not isinstance(lesson, str) or lesson not in MODEL_NAMES:
        raise LessonError("这个章节还没有本地练习。")
    cnn, resnet, dense, rnn = (lesson == name for name in ("cnn", "resnet", "densenet", "rnn"))
    model_name = MODEL_NAMES[lesson]
    if not isinstance(source, str) or len(source.encode("utf-8", errors="replace")) > 12_000:
        raise LessonError("练习文件太长。")
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError) as err:
        raise LessonError("语法错误：请检查冒号、括号和缩进。", getattr(err, "lineno", None), "syntax") from None
    need(sum(1 for _ in ast.walk(tree)) <= 360, tree, "练习仅支持一个小模型。")
    classes = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            classes.append(node)
        elif isinstance(node, ast.Import):
            need(all((n.name, n.asname) in {("torch", None), ("torch.nn", "nn"),
                ("torch.nn.functional", "F")} for n in node.names), node, "只支持 PyTorch 教程中的导入。", "imports" if resnet else None)
        elif isinstance(node, ast.ImportFrom):
            need(node.level == 0 and node.module == "torch" and len(node.names) == 1
                and (node.names[0].name, node.names[0].asname) == ("nn", None),
                node, "只支持 from torch import nn。", "imports" if resnet else None)
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        else:
            need(False, node, f"顶层只写导入和 {model_name} 类；训练与测试由终端运行。")
    need(len(classes) == 1, tree, f"请定义一个 {model_name} 类。", "inherit" if resnet else None)
    cls = classes[0]
    need(cls.name == model_name and len(cls.bases) == 1 and path(cls.bases[0]) == ("nn", "Module")
        and not cls.decorator_list and not cls.keywords and not getattr(cls, "type_params", ()), cls,
        f"类声明应为 class {model_name}(nn.Module):", "inherit" if resnet else None)
    need(len(cls.body) == 2 and all(isinstance(n, ast.FunctionDef) for n in cls.body)
        and {n.name for n in cls.body} == {"__init__", "forward"}, cls, "请写出 __init__ 和 forward 两个方法。", "setup" if resnet else None)
    methods = {n.name: n for n in cls.body}

    def args_for(method, count):
        args = method.args
        need(len(args.args) == count and not (
            args.posonlyargs or args.vararg or args.kwarg or args.kwonlyargs or args.defaults
            or method.decorator_list or method.returns or getattr(method, "type_params", ())
            or any(a.annotation for a in args.args)), method, "请使用普通方法签名，不加装饰器或类型标注。")
        names = [arg.arg for arg in args.args]
        need(names[0] == "self" and len(set(names)) == count and all(NAME.fullmatch(n) for n in names),
            method, "第一个参数应为 self，输入名不要重复。")
        return names

    init = methods["__init__"]
    args_for(init, 1)
    first = init.body[0]
    super_call = first.value if isinstance(first, ast.Expr) else None
    need(isinstance(super_call, ast.Call) and not super_call.args and not super_call.keywords
        and isinstance(super_call.func, ast.Attribute) and super_call.func.attr == "__init__"
        and isinstance(super_call.func.value, ast.Call) and path(super_call.func.value.func) == ("super",)
        and not super_call.func.value.args and not super_call.func.value.keywords,
        first, "请先调用 super().__init__()。", "setup" if not cnn else None)

    layers = {}
    for statement in init.body[1:]:
        need(isinstance(statement, ast.Assign) and len(statement.targets) == 1, statement, "用 self.层名 = nn.层类型(...) 定义层。")
        where, value = path(statement.targets[0]), statement.value
        need(len(where) == 2 and where[0] == "self" and NAME.fullmatch(where[1])
            and where[1] not in layers, statement, "层名须唯一，不以下划线开头。")
        need(isinstance(value, ast.Call), statement, "请用本章节支持的 PyTorch 层。")
        fn = path(value.func)
        if resnet and fn == ("nn", "Conv2d"):
            # Read literal settings only; no allocation from user-chosen sizes.
            args, opts = list(value.args), {}
            for pair in value.keywords:
                need(pair.arg in {"kernel_size", "padding", "bias"} and pair.arg not in opts
                    and isinstance(pair.value, ast.Constant), pair, "BasicBlock 只支持指定的卷积参数。")
                opts[pair.arg] = pair.value
            if len(args) == 2 and "kernel_size" in opts:
                args.append(opts.pop("kernel_size"))
            pad, bias = opts.get("padding"), opts.get("bias")
            need(len(args) == 3 and all(isinstance(v, ast.Constant) and type(v.value) is int for v in args)
                and tuple(v.value for v in args) == (2, 2, 3)
                and set(opts) == {"padding", "bias"} and type(pad.value) is int and pad.value == 1
                and bias.value is False, value, "请保留 2 个通道、3×3 核、padding=1 且不设偏置。", "conv")
            layers[where[1]] = ("resconv",)
            continue
        if resnet and fn == ("nn", "BatchNorm2d"):
            need(not value.keywords and len(value.args) == 1 and isinstance(value.args[0], ast.Constant)
                and type(value.args[0].value) is int and value.args[0].value == 2, value,
                "这两层 BatchNorm2d 要和卷积输出的 2 个通道一致。", "bn")
            layers[where[1]] = ("bn2d",)
            continue
        if rnn and fn in {("nn", "RNN"), ("nn", "Linear")}:
            args, opts = list(value.args), {}
            flags = {"bias", "batch_first", "bidirectional"} if fn[1] == "RNN" else {"bias"}
            for pair in value.keywords:
                need(pair.arg in flags and pair.arg not in opts and isinstance(pair.value, ast.Constant),
                    pair, "这次只用默认 tanh、单层 RNN 和练习指定的布尔开关。")
                opts[pair.arg] = pair.value.value
            sizes = tuple(v.value for v in args) if all(
                isinstance(v, ast.Constant) and type(v.value) is int for v in args) else ()
            if fn[1] == "RNN":
                need(sizes in {(2, 2), (4, 2)} and set(opts) == flags and opts["bias"] is False
                    and opts["batch_first"] is True and opts["bidirectional"] is True, value,
                    "两层分开声明为 RNN(2, 2) 和 RNN(4, 2)，均需 batch_first=True、bidirectional=True、bias=False。")
                layers[where[1]] = ("birnn", sizes[0])
            else:
                need(sizes == (4, 1) and set(opts) == flags and opts["bias"] is False, value,
                    "逐位置读出层需要把 4 维映射成 1 维，bias=False。")
                layers[where[1]] = ("rnnhead",)
            continue
        if dense and fn == ("nn", "Conv2d"):
            args, opts = list(value.args), {}
            for pair in value.keywords:
                need(pair.arg in {"kernel_size", "bias"} and pair.arg not in opts
                    and isinstance(pair.value, ast.Constant), pair, "这里的卷积只接受 kernel_size 和 bias。", "channels")
                opts[pair.arg] = pair.value
            if len(args) == 2 and "kernel_size" in opts:
                args.append(opts.pop("kernel_size"))
            sizes = tuple(v.value for v in args) if all(
                isinstance(v, ast.Constant) and type(v.value) is int for v in args) else ()
            need(sizes in {(2, 1, 1), (3, 1, 1)} and set(opts) == {"bias"} and opts["bias"].value is False,
                value, "两个 1×1 卷积分别读 2、3 个通道，各生成 1 个通道，bias=False。", "channels")
            layers[where[1]] = ("denseconv", sizes[0])
            continue
        if cnn and fn == ("nn", "Conv2d"):
            args = list(value.args)
            if value.keywords:
                need(len(args) == 2 and len(value.keywords) == 1
                    and value.keywords[0].arg == "kernel_size", value, "这里只支持 kernel_size 作为关键字参数。")
                args.append(value.keywords[0].value)
            sizes = tuple(v.value for v in args) if all(
                isinstance(v, ast.Constant) and type(v.value) is int for v in args) else ()
            detail = None
            if sizes == (1, 2) or len(sizes) == 3 and sizes[:2] == (1, 2):
                detail = "kernel"
            elif len(sizes) == 3 and sizes[2] == 3:
                detail = "channels"
            need(sizes == (1, 2, 3), value,
                "卷积层要求 1 个输入通道、2 个输出通道和 3×3 核。", detail)
            layers[where[1]] = ("conv", 1, 2, 3)
            continue
        need(not value.keywords, value, "请使用位置参数定义 Linear 或 ReLU。")
        if not (resnet or dense or rnn) and fn == ("nn", "Linear"):
            need(len(value.args) == 2 and all(isinstance(x, ast.Constant) and type(x.value) is int
                and 1 <= x.value <= 16 for x in value.args), statement, "Linear 需要两个 1 到 16 的整数维度。")
            layers[where[1]] = ("linear", *(x.value for x in value.args))
        elif not rnn and fn == ("nn", "ReLU"):
            need(not value.args, statement, "当前练习的 ReLU 不需要参数。")
            layers[where[1]] = ("relu",)
        else:
            if rnn:
                raise LessonError("这里只声明双向 RNN 和逐位置的 Linear 读出。", statement.lineno)
            if dense:
                raise LessonError("DenseBlock 的层只支持 1×1 Conv2d 和 ReLU。", statement.lineno)
            support = "BasicBlock 支持 Conv2d、BatchNorm2d 和 ReLU。" if resnet else (
                "CNN 支持 Conv2d、Linear 和 ReLU。" if cnn else "这节课的层支持 nn.Linear 和 nn.ReLU。")
            raise LessonError(support, statement.lineno)
    params = [shape for shape in layers.values() if shape[0] != "relu"]
    if resnet:
        # Declaration order may differ; grade verifies the actual connections.
        need(len(layers) <= 6 and params.count(("resconv",)) == 2
            and params.count(("bn2d",)) == 2 and len(params) == 4, init,
            "请准备两层卷积和两层 BatchNorm2d，每层使用不同的名称。")
    elif rnn:
        need(sorted(layers.values()) == [("birnn", 2), ("birnn", 4), ("rnnhead",)], init,
            "需要两个不同输入宽度的双向层，以及一个逐位置读出层。")
    elif dense:
        need(len(layers) <= 4 and sorted(params) == [("denseconv", 2), ("denseconv", 3)], init,
            "需要两个不同的卷积核：一个读原来的 2 通道，一个读拼接后的 3 通道。", "channels")
    elif cnn:
        need(len(layers) <= 3 and params == [("conv", 1, 2, 3), ("linear", 2, 3)], init,
            "先声明 1→2 的卷积，再声明把 2 维映射到 3 类的 Linear。")
    else:
        need(len(layers) <= 4 and params == [("linear", 2, 2), ("linear", 2, 1)], init,
            "请按 2→2、2→1 的顺序定义两个 Linear 层。", "shapes" if len(params) == 2 else None)

    forward = methods["forward"]
    var = args_for(forward, 2)[1]
    need(1 <= len(forward.body) <= 8 and isinstance(forward.body[-1], ast.Return), forward,
        "forward 请以 return 结束。")
    local = {var}
    operations = []

    def expression(node, depth=0):
        need(depth <= 10, node, "请把过深的表达式拆成几行。")
        if isinstance(node, ast.Name) and node.id in local:
            return ("var", node.id)
        if resnet and isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return ("add", expression(node.left, depth + 1), expression(node.right, depth + 1), node.lineno)
        if rnn and isinstance(node, ast.Subscript):
            idx = node.slice
            need(isinstance(idx, ast.Constant) and type(idx.value) is int and idx.value in (0, 1),
                node, "这里只支持读取 RNN 返回的两项：逐位置序列或最终状态。")
            return ("rnnpart", expression(node.value, depth + 1), idx.value, node.lineno)
        need(isinstance(node, ast.Call), node, "这里只支持变量和课程允许的张量运算。")
        if dense and path(node.func) == ("torch", "cat"):
            if len(node.args) == 2 and not node.keywords:
                pack, axis = node.args
            else:
                need(len(node.args) == 1 and len(node.keywords) == 1 and node.keywords[0].arg == "dim",
                    node, "拼接时请明确指定通道轴。", "concat")
                pack, axis = node.args[0], node.keywords[0].value
            need(isinstance(axis, ast.Constant) and type(axis.value) is int and axis.value == 1,
                node, "NCHW 的通道轴是 dim=1；不要沿批次或空间轴拼接。", "concat")
            need(isinstance(pack, (ast.Tuple, ast.List)) and 2 <= len(pack.elts) <= 3,
                node, "请用列表或元组把两组或三组特征交给拼接。", "concat")
            return ("cat", tuple(expression(child, depth + 1) for child in pack.elts), node.lineno)
        if cnn and isinstance(node.func, ast.Attribute) and node.func.attr == "mean":
            if node.keywords:
                need(not node.args and len(node.keywords) == 1 and node.keywords[0].arg == "dim",
                    node, "平均汇聚只接受空间轴 dim=(-2, -1)。", "pool")
                dims = node.keywords[0].value
            else:
                need(len(node.args) == 1, node, "请指定平均汇聚的两个空间轴。", "pool")
                dims = node.args[0]
            def is_neg_dim(n, expected):
                return isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub) and isinstance(n.operand, ast.Constant) and type(n.operand.value) is int and n.operand.value == expected
            need(isinstance(dims, (ast.Tuple, ast.List)) and len(dims.elts) == 2
                and (all(is_neg_dim(n,d) for n,d in zip(dims.elts,[2,1]))
                    or all(is_neg_dim(n,d) for n,d in zip(dims.elts,[1,2]))),
                node, "平均汇聚只接受空间轴 dim=(-2, -1)。", "pool")
            return ("spatial_mean", expression(node.func.value, depth + 1), "builtin")
        need(not node.keywords, node, "这里的层调用请使用位置参数。")
        fn = path(node.func)
        if fn in {("torch", "relu"), ("F", "relu")} or (len(fn) == 2 and fn[0] == "self" and fn[1] in layers):
            need(len(node.args) == 1, node, "层调用需要一个输入张量。")
            return ("relu" if fn[0] in {"torch", "F"} else fn[1], expression(node.args[0], depth + 1), "builtin" if fn[0] in {"torch", "F"} else "layer")
        if isinstance(node.func, ast.Attribute) and node.func.attr == "relu" and not node.args:
            return ("relu", expression(node.func.value, depth + 1), "builtin")
        raise LessonError("这个调用不在本章支持的 PyTorch 范围内。", node.lineno)

    for statement in forward.body[:-1]:
        target = statement.targets[0] if isinstance(statement, ast.Assign) and len(statement.targets) == 1 else None
        if rnn and isinstance(target, (ast.Tuple, ast.List)):
            need(len(target.elts) == 2 and all(isinstance(n, ast.Name) and
                (n.id == "_" or NAME.fullmatch(n.id)) and n.id != "self" for n in target.elts)
                and target.elts[0].id != target.elts[1].id, target,
                "请用两个不同的变量接收 RNN 返回值；不使用的值可以写成 _。")
            names = tuple(n.id for n in target.elts)
            operations.append((names, expression(statement.value), target.lineno))
            local.update(names)
            continue
        need(isinstance(statement, ast.Assign) and len(statement.targets) == 1
            and isinstance(statement.targets[0], ast.Name) and NAME.fullmatch(statement.targets[0].id)
            and statement.targets[0].id != "self", statement, "中间结果请赋给简单的局部变量。")
        name = statement.targets[0].id
        operations.append((name, expression(statement.value)))
        local.add(name)
    return layers, var, tuple(operations), expression(forward.body[-1].value)


class ParsedNetwork(nn.Module):
    def __init__(self, plan):
        super().__init__()
        specs, self.input_name, self.ops, self.result = plan
        supported = {"linear": nn.Linear, "relu": nn.ReLU, "conv": nn.Conv2d,
                     "resconv": lambda: nn.Conv2d(2, 2, 3, padding=1, bias=False),
                     "bn2d": lambda: nn.BatchNorm2d(2),
                     "denseconv": lambda c: nn.Conv2d(c, 1, 1, bias=False),
                     "birnn": lambda d: nn.RNN(d, 2, batch_first=True, bidirectional=True, bias=False),
                     "rnnhead": lambda: nn.Linear(4, 1, bias=False)}
        self.layers = nn.ModuleList(supported[s[0]](*s[1:]) for s in specs.values()).double()
        self.lookup = {name: i for i, name in enumerate(specs)}
        self.linear = [layer for layer in self.layers if isinstance(layer, nn.Linear)]

    def forward(self, x):
        env = {self.input_name: x}

        def parts(result, line):
            if not (isinstance(result, tuple) and len(result) == 2):
                raise LessonError("只有 RNN 层返回「逐位置序列、最终状态」这两项。", line)
            return result

        def visit(expr):
            if len(expr) == 2:
                return env[expr[1]]
            if expr[0] == "add" and len(expr) == 4:
                a, b = visit(expr[1]), visit(expr[2])
                if a.shape != b.shape:
                    raise LessonError("残差相加要求两个张量形状完全相同，不做广播。", expr[3], "merge")
                return a + b
            if expr[0] == "rnnpart" and len(expr) == 4:
                return parts(visit(expr[1]), expr[3])[expr[2]]
            if expr[0] == "cat" and isinstance(expr[2], int):
                tensors = tuple(visit(child) for child in expr[1])
                shape = tensors[0].shape
                if (any(p.ndim != 4 or (p.shape[0], *p.shape[2:]) != (shape[0], *shape[2:]) for p in tensors)
                    or sum(p.shape[1] for p in tensors) > 4):
                    raise LessonError("只沿通道追加特征，批次与空间尺寸不变，最多 4 通道。", expr[2], "concat")
                return torch.cat(tensors, dim=1)
            name, child, op = expr
            arg = visit(child)
            if not isinstance(arg, torch.Tensor):
                raise LessonError("RNN 返回两项。把逐位置序列取出来，再传给下一层。")
            if op == "builtin":
                if name == "spatial_mean":
                    if arg.ndim != 4:
                        raise LessonError("空间平均要接收形状 [N, C, H, W] 的四维特征图。", hint="pool")
                    return arg.mean(dim=(-2, -1))
                return torch.relu(arg)
            return self.layers[self.lookup[name]](arg)

        for name, expr, *line in self.ops:
            result = visit(expr)
            if line:
                env.update(zip(name, parts(result, line[0])))
            else:
                env[name] = result
        return visit(self.result)


def fixture(model):
    w1, w2 = model.linear
    with torch.no_grad():
        w1.weight.copy_(torch.tensor([[.8, -.4], [-.3, .75]], dtype=torch.float64))
        w1.bias.copy_(torch.tensor([.10, -.04], dtype=torch.float64))
        w2.weight.copy_(torch.tensor([[.62, -.50]], dtype=torch.float64))
        w2.bias.fill_(.07)
    return w1, w2


def run(source, grade):
    model = ParsedNetwork(parse_model(source))
    w1, w2 = fixture(model)
    x = torch.tensor([[.7, -.2]], dtype=torch.float64)
    y = torch.tensor([[.8]], dtype=torch.float64)
    try:
        pred = model(x)
        if pred.shape != (1, 1):
            raise LessonError(f"输出张量应为 (1, 1)，当前是 {tuple(pred.shape)}。检查最后一层。")
        loss = .5 * (pred - y).square().mean()
        loss.backward()
        opt = torch.optim.SGD(model.parameters(), lr=.12)
        opt.step()
        with torch.no_grad():
            updated = .5 * (model(x) - y).square().mean()
        lines = [f"PyTorch {torch.__version__} · CPU",
                 f"公开样例  shape={tuple(pred.shape)}  ŷ={pred.item():.5f}",
                 f"反传 + SGD  loss {loss.item():.5f} → {updated.item():.5f}"]
        if grade:
            w1, w2 = fixture(model)
            model.zero_grad(set_to_none=True)
            batch = torch.tensor([[.7, -.2], [-.7, .9], [.4, .8], [-.4, -.8]], dtype=torch.float64, requires_grad=True)
            ref1 = [q.detach().clone().requires_grad_() for q in w1.parameters()]
            ref2 = [q.detach().clone().requires_grad_() for q in w2.parameters()]
            reference_x = batch.detach().clone().requires_grad_()
            expected = nn.functional.linear(torch.relu(nn.functional.linear(reference_x, *ref1)), *ref2)
            actual = model(batch)
            if actual.shape != expected.shape or not torch.allclose(actual, expected):
                return {"ok": False, "lines": lines + ["✗ 多样本输出不符：检查隐藏层 ReLU 和最后一层的连线。"]}
            actual.sum().backward()
            expected.sum().backward()
            grads = [(batch.grad, reference_x.grad), *[(p.grad, q.grad)
                for p, q in zip([*w1.parameters(), *w2.parameters()], [*ref1, *ref2])]]
            if not all(a is not None and torch.allclose(a, b) for a, b in grads):
                return {"ok": False, "lines": lines + ["✗ 梯度不符：检查输入到输出之间是否断开。"]}
            lines += ["✓ 批量形状、预测与参考一致。", "✓ 输入和全部参数的梯度一致。"]
        return {"ok": True, "lines": lines}
    except RuntimeError:
        raise LessonError("张量计算失败。检查 forward 中层的次序、输入维度和返回值。") from None


def run_cnn(source, grade):
    model = ParsedNetwork(parse_model(source, "cnn"))
    conv = next(m for m in model.layers if isinstance(m, nn.Conv2d))
    (head,) = model.linear
    with torch.no_grad():
        for i, p in enumerate(model.parameters()):
            p.copy_(torch.linspace(-.22 + .01*i, .26, p.numel(), dtype=torch.float64).reshape_as(p))
    samples = torch.linspace(-1, .8, 50, dtype=torch.float64).reshape(2, 1, 5, 5)
    targets = torch.tensor([[.12, .18, -.24], [-.12, .21, .31]], dtype=torch.float64)
    def check_input(batch):
        actual = model(batch)
        if actual.shape != (batch.shape[0], 3):
            raise LessonError(f"输出形状应为 ({batch.shape[0]}, 3)，当前是 {tuple(actual.shape)}。", hint="head")
        return actual
    try:
        x, target = samples[:1], targets[:1]
        pred = check_input(x)
        original = [p.detach().clone() for p in model.parameters()]
        loss = .5 * (pred - target).square().mean()
        loss.backward()
        torch.optim.SGD(model.parameters(), lr=.15).step()
        with torch.no_grad():
            new_loss = .5 * (check_input(x) - target).square().mean()
        score = ", ".join(f"{v:.5f}" for v in pred[0].detach().tolist())
        lines = [f"PyTorch {torch.__version__} · CPU",
                 f"公开样例 [1, 1, 5, 5] → {tuple(pred.shape)}，logits=[{score}]",
                 f"反传 + SGD  loss {loss.item():.5f} → {new_loss.item():.5f}"]
        if grade:
            with torch.no_grad():
                for p, fixed in zip(model.parameters(), original):
                    p.copy_(fixed)
            model.zero_grad(set_to_none=True)
            large = torch.linspace(-.6, 1.1, 98, dtype=torch.float64).reshape(2, 1, 7, 7)
            for batch in (samples,large):
                model.zero_grad(set_to_none=True)
                a = batch.detach().clone().requires_grad_()
                b = batch.detach().clone().requires_grad_()
                cp = [p.detach().clone().requires_grad_() for p in conv.parameters()]
                lp = [p.detach().clone().requires_grad_() for p in head.parameters()]
                features = torch.relu(nn.functional.conv2d(b, *cp))
                expected = nn.functional.linear(features.mean(dim=(-2,-1)), *lp)
                actual = check_input(a)
                if not torch.allclose(actual, expected, rtol=1e-7, atol=1e-10):
                    return {"ok": False, "lines": lines + ["✗ 输出不符：检查卷积后的 ReLU 与空间平均汇聚。"]}
                actual.square().sum().backward()
                expected.square().sum().backward()
                pairs = [(a.grad, b.grad), *((p.grad,q.grad) for p,q in zip(model.parameters(),[*cp,*lp]))]
                if not all(p is not None and torch.allclose(p,q,rtol=1e-7,atol=1e-10) for p,q in pairs):
                    return {"ok": False, "lines": lines + ["✗ 梯度不符：检查每个样本到输出的连接。"]}
            lines += ["✓ 两种输入尺寸、批量形状与预测一致。", "✓ 输入、卷积核和读出层的梯度一致。"]
        return {"ok": True, "lines": lines}
    except RuntimeError:
        raise LessonError("张量计算失败。检查通道顺序、空间平均和 Linear 的输入宽度。") from None


def run_resnet(source, grade):
    model = ParsedNetwork(parse_model(source, "resnet")).eval()
    convs = [m for m in model.layers if isinstance(m, nn.Conv2d)]
    norms = [m for m in model.layers if isinstance(m, nn.BatchNorm2d)]
    f = nn.functional
    with torch.no_grad():
        for i, layer in enumerate(convs):
            grid = torch.arange(layer.weight.numel(), dtype=torch.float64)
            layer.weight.copy_((torch.sin(grid*.79+i*.51)*.18).reshape_as(layer.weight))
        for i, norm in enumerate(norms):
            norm.running_mean.copy_(torch.tensor([-.12+i*.047, .08-i*.019], dtype=torch.float64))
            norm.running_var.copy_(torch.tensor([.59+i*.12, 1.23-i*.07], dtype=torch.float64))
            norm.weight.copy_(torch.tensor([.86+i*.06, 1.17-i*.08], dtype=torch.float64))
            norm.bias.copy_(torch.tensor([.045-i*.07, -.13+i*.033], dtype=torch.float64))

    def samples(n, h, w):
        ids = torch.arange(n * 2 * h * w, dtype=torch.float64).reshape(n, 2, h, w)
        return torch.sin(ids*.56)*.64+torch.cos(ids*.17)*.24

    def forward_checked(x):
        y = model(x)
        if y.shape != x.shape:
            raise LessonError(f"恒等 BasicBlock 输出应保持 {tuple(x.shape)}，目前是 {tuple(y.shape)}。", hint="merge")
        return y

    try:
        public = samples(1, 4, 4)
        target = torch.full_like(public, .18)
        pred = forward_checked(public)
        fixed = [p.detach().clone() for p in model.parameters()]
        loss = .5 * (pred - target).square().mean()
        loss.backward()
        torch.optim.SGD(model.parameters(), lr=.035).step()
        with torch.no_grad():
            updated = .5 * (forward_checked(public) - target).square().mean()
        lines = [f"PyTorch {torch.__version__} · CPU",
                 f"公开样例 {tuple(public.shape)} → {tuple(pred.shape)}；输出均值={pred.mean().item():.5f}",
                 f"固定 BN 统计量；反传 + SGD  loss {loss.item():.5f} → {updated.item():.5f}"]
        if grade:
            with torch.no_grad():
                for p, v in zip(model.parameters(), fixed):
                    p.copy_(v)
            for x in (samples(2, 4, 4), samples(2, 5, 7)):
                model.zero_grad(set_to_none=True)
                a = x.detach().clone().requires_grad_()
                b = x.detach().clone().requires_grad_()
                def clone(p):
                    return p.detach().clone().requires_grad_()
                cp = [(m.weight, clone(m.weight)) for m in convs]
                n1, n2 = norms
                bn = [[(n.weight, clone(n.weight)), (n.bias, clone(n.bias))] for n in norms]
                def hop(value, i):
                    n = (n1, n2)[i]
                    return f.batch_norm(f.conv2d(value, cp[i][1], padding=1),
                        n.running_mean, n.running_var, bn[i][0][1], bn[i][1][1],
                        training=False, eps=n.eps)
                expected = torch.relu(hop(torch.relu(hop(b, 0)), 1) + b)
                actual = forward_checked(a)
                if not torch.allclose(actual, expected, rtol=1e-7, atol=1e-10):
                    return {"ok": False, "lines": lines + ["✗ 输出不符：核对主路两次卷积／BN、加法位置及两次激活。"]}
                actual.square().sum().backward()
                expected.square().sum().backward()
                grads = [(a.grad, b.grad), *((p.grad,q.grad) for p,q in [*cp,*bn[0],*bn[1]])]
                if not all(p is not None and q is not None and torch.allclose(p,q,rtol=1e-7,atol=1e-10) for p,q in grads):
                    return {"ok": False, "lines": lines + ["✗ 梯度不符：检查捷径或主路是否绕开了输入。"]}
            lines += ["✓ 两种空间尺寸的批量形状与预测一致。", "✓ 双路输入、卷积核和 BN 参数的梯度一致。"]
        return {"ok": True, "lines": lines}
    except RuntimeError:
        raise LessonError("张量计算失败。检查卷积填充、BN 通道与残差相加前的形状。") from None


def run_dense(source, grade):
    model = ParsedNetwork(parse_model(source, "densenet"))
    convs = sorted((m for m in model.layers if isinstance(m, nn.Conv2d)), key=lambda m: m.in_channels)
    fixed = [torch.tensor(v, dtype=torch.float64).reshape(1, -1, 1, 1)
        for v in ([.65, -.45], [-.38, .62, .71])]
    f = nn.functional
    with torch.no_grad():
        for layer, weight in zip(convs, fixed):
            layer.weight.copy_(weight)

    def sample(n, h, w):
        ids = torch.arange(n * 2 * h * w, dtype=torch.float64).reshape(n, 2, h, w)
        return torch.sin(ids * .57) * .76 + torch.cos(ids * .23) * .31

    def checked(x):
        actual = model(x)
        shape = (x.shape[0], 4, *x.shape[2:])
        if actual.shape != shape:
            raise LessonError(f"输出应为 {shape}，目前是 {tuple(actual.shape)}。保留原始通道，再追加每层新增通道。", hint="preserve")
        return actual

    def objective(y):
        weight = y.new_tensor([.7, -.4, .32, -.58]).reshape(1, 4, 1, 1)
        return .5 * ((y - weight) ** 2 * (1 + weight)).mean()

    def reference(x, weights):
        a = f.conv2d(x, weights[0]).relu()
        b = f.conv2d(torch.cat([x, a], dim=1), weights[1]).relu()
        return torch.cat([x, a, b], dim=1)

    try:
        x = sample(1, 3, 4)
        y = checked(x)
        loss = objective(y)
        loss.backward()
        torch.optim.SGD(model.parameters(), lr=.15).step()
        with torch.no_grad():
            updated = objective(checked(x))
        pixel = ", ".join(f"{v:.5f}" for v in y[0, :, 0, 0].detach().tolist())
        lines = [f"PyTorch {torch.__version__} · CPU",
                 f"公开样例 {tuple(x.shape)} → {tuple(y.shape)}；左上像素=[{pixel}]",
                 f"反传 + SGD  loss {loss.item():.5f} → {updated.item():.5f}"]
        if grade:
            with torch.no_grad():
                for layer, weight in zip(convs, fixed):
                    layer.weight.copy_(weight)
            for sample_batch in (sample(2, 3, 4), sample(2, 5, 7)):
                model.zero_grad(set_to_none=True)
                a = sample_batch.detach().clone().requires_grad_()
                b = sample_batch.detach().clone().requires_grad_()
                weights = [w.detach().clone().requires_grad_() for w in fixed]
                expected, actual = reference(b, weights), checked(a)
                if not torch.allclose(actual, expected, rtol=1e-7, atol=1e-10):
                    return {"ok": False, "lines": lines + ["✗ 输出不符：检查两次拼接的通道顺序，以及每个新特征的 ReLU。"]}
                objective(actual).backward()
                objective(expected).backward()
                grads = [(a.grad, b.grad), *((m.weight.grad, w.grad) for m, w in zip(convs, weights))]
                if not all(p is not None and q is not None and torch.allclose(p, q, rtol=1e-7, atol=1e-10) for p, q in grads):
                    return {"ok": False, "lines": lines + ["✗ 梯度不符：检查旧特征是否还连到所有使用它的地方。"]}
            lines += ["✓ 两种空间尺寸的批量形状和全部通道一致。", "✓ 输入和两个卷积核的梯度一致。"]
        return {"ok": True, "lines": lines}
    except RuntimeError:
        raise LessonError("张量计算失败。检查第二层是不是读到了 3 个通道，以及返回值是否保留旧特征。", hint="channels") from None


def run_rnn(source, grade):
    model = ParsedNetwork(parse_model(source, "rnn"))
    layers = sorted((p for p in model.layers if isinstance(p, nn.RNN)), key=lambda p: p.input_size)
    (head,) = model.linear
    params = [p for layer in layers for p in layer.parameters()] + [head.weight]
    with torch.no_grad():
        for i, p in enumerate(params):
            grid = torch.arange(p.numel(), dtype=p.dtype)
            p.copy_((.39*torch.sin(grid*.86+i*.91)+.08*torch.cos(grid*.43-i)).reshape_as(p))
    frozen = [p.detach().clone() for p in params]

    def sample(n, t):
        g = torch.arange(n*t*2, dtype=torch.float64).reshape(n, t, 2)
        return .67*torch.sin(.51*g)+.27*torch.cos(.83*g)

    def objective(value):
        weights = torch.linspace(.4, 1.1, value.shape[1], dtype=value.dtype).reshape(1, -1, 1)
        return .5*((value-.24).square()*weights).mean()

    def checked(x):
        y = model(x)
        shape = (*x.shape[:2], 1)
        if not isinstance(y, torch.Tensor) or y.shape != shape:
            raise LessonError(f"请返回每个时间位的预测 {shape}，不是最终隐藏状态或整个 RNN 返回值。")
        return y

    def reference(x, weights):
        def scan(seq, wx, wh, reverse):
            state = seq.new_zeros(seq.shape[0], 2)
            values = []
            for t in (range(seq.shape[1]-1, -1, -1) if reverse else range(seq.shape[1])):
                state = torch.tanh(nn.functional.linear(seq[:, t], wx) + nn.functional.linear(state, wh))
                values.append(state)
            if reverse:
                values.reverse()
            return torch.stack(values, dim=1)

        for i in (0, 4):
            x = torch.cat((scan(x, weights[i], weights[i+1], False),
                scan(x, weights[i+2], weights[i+3], True)), dim=2)
        return nn.functional.linear(x, weights[-1])

    try:
        x = sample(1, 3)
        y = checked(x)
        loss = objective(y)
        loss.backward()
        torch.optim.SGD(model.parameters(), lr=.11).step()
        with torch.no_grad():
            updated = objective(checked(x))
        frame = ", ".join(f"{v:.5f}" for v in y[0, :, 0].detach().tolist())
        lines = [f"PyTorch {torch.__version__} · CPU",
                 f"公开样例 {tuple(x.shape)} → {tuple(y.shape)}；逐位预测=[{frame}]",
                 f"反传 + SGD  loss {loss.item():.5f} → {updated.item():.5f}"]
        if grade:
            with torch.no_grad():
                for p, value in zip(params, frozen):
                    p.copy_(value)
            for n, t in ((2, 3), (3, 5)):
                model.zero_grad(set_to_none=True)
                a = sample(n, t).requires_grad_()
                b = a.detach().clone().requires_grad_()
                weights = [w.detach().clone().requires_grad_() for w in frozen]
                actual, wanted = checked(a), reference(b, weights)
                if not torch.allclose(actual, wanted, rtol=1e-7, atol=1e-10):
                    return {"ok": False, "lines": lines + ["✗ 逐位置预测不符：检查两层的顺序和同一时刻的方向拼接。"]}
                objective(actual).backward()
                objective(wanted).backward()
                grads = [(a.grad, b.grad), *((p.grad, w.grad) for p, w in zip(params, weights))]
                if not all(u is not None and v is not None and torch.allclose(u, v, rtol=1e-7, atol=1e-10) for u, v in grads):
                    return {"ok": False, "lines": lines + ["✗ 梯度不符：检查送进第二层的是整条状态序列。"]}
            lines += ["✓ 两种序列长度的批量形状与逐位预测一致。", "✓ 输入、两层双向权重和读出层的梯度一致。"]
        return {"ok": True, "lines": lines}
    except RuntimeError:
        raise LessonError("张量计算失败。检查各层的输入宽度，以及有没有把最终状态当作时间序列。") from None


class Handler(BaseHTTPRequestHandler):
    server_version = "NNlab/1"

    def setup(self):
        self.request.settimeout(5)
        super().setup()

    def respond(self, code, data, mime):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(data)

    def result(self, code, body):
        self.respond(code, json.dumps(body, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def trusted_host(self):
        port = self.server.server_address[1]
        return self.headers.get("Host") in {f"127.0.0.1:{port}", f"localhost:{port}"}

    def do_GET(self):
        if not self.trusted_host():
            self.send_error(403)
        elif urlsplit(self.path).path in {"/", "/index.html"}:
            self.respond(200, (ROOT / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/status":
            self.result(200, {"ok": True, "engine": "PyTorch CPU"})
        else:
            self.send_error(404)

    def do_POST(self):
        host = self.headers.get("Host")
        if not self.trusted_host() or self.headers.get("Origin", f"http://{host}") != f"http://{host}":
            return self.result(403, {"ok": False, "lines": ["请求不是来自当前工作台。"]})
        if self.path != "/api/run":
            return self.send_error(404)
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if not 0 < length <= LIMIT or self.headers.get_content_type() != "application/json":
            return self.result(400, {"ok": False, "lines": ["请求格式或大小无效。"]})
        if not LOCK.acquire(blocking=False):
            return self.result(429, {"ok": False, "lines": ["终端正在运行，稍后重试。"]})
        try:
            request = json.loads(self.rfile.read(length))
            if not isinstance(request, dict) or request.get("mode") not in ("run", "grade"):
                raise LessonError("无效的练习请求。")
            lesson = request.get("lesson", "mlp")
            if not isinstance(lesson, str) or lesson not in MODEL_NAMES:
                raise LessonError("这个章节还没有本地练习。")
            runner = {"mlp": run, "cnn": run_cnn, "resnet": run_resnet, "densenet": run_dense, "rnn": run_rnn}[lesson]
            result = runner(request.get("source"), request["mode"] == "grade")
            self.result(200, result)
        except LessonError as err:
            self.result(422, {"ok": False, "line": err.line, "lines": [str(err)], "hint": err.hint})
        except (ValueError, OSError, RecursionError):
            self.result(400, {"ok": False, "lines": ["请求无法读取。"]})
        finally:
            LOCK.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run NNlab on your own machine only.")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="Open the local lesson in a browser.")
    options = parser.parse_args()
    torch.set_num_threads(1)
    with ThreadingHTTPServer(("127.0.0.1", options.port), Handler) as server:
        url = f"http://127.0.0.1:{server.server_address[1]}/"
        print(f"NNlab: {url}   (Ctrl-C to stop)", flush=True)
        if options.open:
            opener = Timer(.25, lambda: webbrowser.open(url))
            opener.daemon = True
            opener.start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
