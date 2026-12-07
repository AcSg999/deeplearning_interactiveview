"""Local DL Atlas runner. Learner code is parsed, never executed as Python."""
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
    if lesson not in ("mlp", "cnn"):
        raise LessonError("这个章节还没有本地练习。")
    cnn = lesson == "cnn"
    model_name = "TinyCNN" if cnn else "TinyMLP"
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
                ("torch.nn.functional", "F")} for n in node.names), node, "只支持 PyTorch 教程中的导入。")
        elif isinstance(node, ast.ImportFrom):
            need(node.level == 0 and node.module == "torch" and len(node.names) == 1
                and (node.names[0].name, node.names[0].asname) == ("nn", None),
                node, "只支持 from torch import nn。")
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        else:
            need(False, node, f"顶层只写导入和 {model_name} 类；训练与测试由终端运行。")
    need(len(classes) == 1, tree, f"请定义一个 {model_name} 类。")
    cls = classes[0]
    need(cls.name == model_name and len(cls.bases) == 1 and path(cls.bases[0]) == ("nn", "Module")
        and not cls.decorator_list and not cls.keywords and not getattr(cls, "type_params", ()), cls,
        f"类声明应为 class {model_name}(nn.Module):")
    need(len(cls.body) == 2 and all(isinstance(n, ast.FunctionDef) for n in cls.body)
        and {n.name for n in cls.body} == {"__init__", "forward"}, cls, "请写出 __init__ 和 forward 两个方法。")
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
        if fn == ("nn", "Linear"):
            need(len(value.args) == 2 and all(isinstance(x, ast.Constant) and type(x.value) is int
                and 1 <= x.value <= 16 for x in value.args), statement, "Linear 需要两个 1 到 16 的整数维度。")
            layers[where[1]] = ("linear", *(x.value for x in value.args))
        elif fn == ("nn", "ReLU"):
            need(not value.args, statement, "当前练习的 ReLU 不需要参数。")
            layers[where[1]] = ("relu",)
        else:
            raise LessonError("CNN 支持 Conv2d、Linear 和 ReLU。" if cnn else "这节课的层支持 nn.Linear 和 nn.ReLU。", statement.lineno)
    params = [shape for shape in layers.values() if shape[0] != "relu"]
    if cnn:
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
        need(isinstance(node, ast.Call), node, "这里只支持变量和课程允许的张量运算。")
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
        supported = {"linear": nn.Linear, "relu": nn.ReLU, "conv": nn.Conv2d}
        self.layers = nn.ModuleList(supported[s[0]](*s[1:]) for s in specs.values()).double()
        self.lookup = {name: i for i, name in enumerate(specs)}
        self.linear = [layer for layer in self.layers if isinstance(layer, nn.Linear)]

    def forward(self, x):
        env = {self.input_name: x}

        def visit(expr):
            if len(expr) == 2:
                return env[expr[1]]
            name, child, op = expr
            arg = visit(child)
            if op == "builtin":
                if name == "spatial_mean":
                    if arg.ndim != 4:
                        raise LessonError("空间平均要接收形状 [N, C, H, W] 的四维特征图。", hint="pool")
                    return arg.mean(dim=(-2, -1))
                return torch.relu(arg)
            return self.layers[self.lookup[name]](arg)

        for name, expr in self.ops:
            env[name] = visit(expr)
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


class Handler(BaseHTTPRequestHandler):
    server_version = "DLAtlas/1"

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
            if lesson not in ("mlp", "cnn"):
                raise LessonError("这个章节还没有本地练习。")
            runner = run_cnn if lesson == "cnn" else run
            result = runner(request.get("source"), request["mode"] == "grade")
            self.result(200, result)
        except LessonError as err:
            self.result(422, {"ok": False, "line": err.line, "lines": [str(err)], "hint": err.hint})
        except (ValueError, OSError, RecursionError):
            self.result(400, {"ok": False, "lines": ["请求无法读取。"]})
        finally:
            LOCK.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run DL Atlas on your own machine only.")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="Open the local lesson in a browser.")
    options = parser.parse_args()
    torch.set_num_threads(1)
    with ThreadingHTTPServer(("127.0.0.1", options.port), Handler) as server:
        url = f"http://127.0.0.1:{server.server_address[1]}/"
        print(f"DL Atlas: {url}   (Ctrl-C to stop)", flush=True)
        if options.open:
            opener = Timer(.25, lambda: webbrowser.open(url))
            opener.daemon = True
            opener.start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
