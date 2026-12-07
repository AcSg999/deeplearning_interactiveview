import unittest
from serve import LessonError, parse_model, run, run_cnn, run_dense, run_resnet, run_rnn

MODEL = """import torch
from torch import nn

class TinyMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(2, 2)
        self.out = nn.Linear(2, 1)

    def forward(self, x):
        h = torch.relu(self.hidden(x))
        return self.out(h)
"""


CNN_MODEL = """import torch
from torch import nn

class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.detector = nn.Conv2d(1, 2, kernel_size=3)
        self.readout = nn.Linear(2, 3)

    def forward(self, x):
        feat = self.detector(x).relu()
        pooled = feat.mean(dim=(-2, -1))
        return self.readout(pooled)
"""


RES_BLOCK = """import torch
from torch import nn

class BasicBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Conv2d(2, 2, 3, padding=1, bias=False)
        self.norm_a = nn.BatchNorm2d(2)
        self.second = nn.Conv2d(2, 2, kernel_size=3, padding=1, bias=False)
        self.norm_b = nn.BatchNorm2d(2)

    def forward(self, x):
        h = self.norm_a(self.first(x)).relu()
        r = self.norm_b(self.second(h))
        return torch.relu(r + x)
"""


DENSE_BLOCK = """import torch
from torch import nn

class DenseBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Conv2d(2, 1, kernel_size=1, bias=False)
        self.b = nn.Conv2d(3, 1, 1, bias=False)

    def forward(self, x):
        one = self.a(x).relu()
        merged = torch.cat((x, one), 1)
        two = torch.relu(self.b(merged))
        return torch.cat([merged, two], dim=1)
"""


class DenseRunnerTest(unittest.TestCase):
    def test_preserves_channels_and_checks_gradients(self):
        result = run_dense(DENSE_BLOCK, True)
        self.assertTrue(result["ok"], result)
        self.assertIn("(1, 2, 3, 4) → (1, 4, 3, 4)", result["lines"][1])
        self.assertIn("输入和两个卷积核的梯度一致", result["lines"][-1])

    def test_accepts_renaming_and_reordered_registrations(self):
        alt = DENSE_BLOCK.replace("self.a = nn.Conv2d(2, 1, kernel_size=1, bias=False)\n        self.b = nn.Conv2d(3, 1, 1, bias=False)",
            "self.second = nn.Conv2d(3, 1, 1, bias=False)\n        self.a = nn.Conv2d(2, 1, 1, bias=False)")
        alt = alt.replace("self.b(merged)", "self.second(merged)").replace("[merged, two]", "[x, one, two]")
        self.assertTrue(run_dense(alt, True)["ok"])

    def test_shape_is_not_enough_when_values_or_order_change(self):
        for code in (DENSE_BLOCK.replace("[merged, two]", "[two, merged]"),
                     DENSE_BLOCK.replace("self.a(x).relu()", "self.a(x)"),
                     DENSE_BLOCK.replace("(x, one), 1", "(one, x), 1")):
            with self.subTest(code=code):
                result = run_dense(code, True)
                self.assertFalse(result["ok"])
                self.assertIn("输出不符", result["lines"][-1])
        with self.assertRaisesRegex(LessonError, "保留原始通道"):
            run_dense(DENSE_BLOCK.replace("return torch.cat([merged, two], dim=1)", "return two"), False)

    def test_rejects_wrong_axis_and_out_of_lesson_ops(self):
        for bad in ("0", "2", "True", "1+0"):
            with self.subTest(axis=bad), self.assertRaises(LessonError) as cm:
                parse_model(DENSE_BLOCK.replace("dim=1", "dim="+bad), "densenet")
            self.assertEqual(cm.exception.hint, "concat")
            self.assertEqual(cm.exception.line, 14)
        with self.assertRaisesRegex(LessonError, "最多 4 通道"):
            run_dense(DENSE_BLOCK.replace("[merged, two]", "[x, merged, two]"), False)
        with self.assertRaises(LessonError):
            parse_model(DENSE_BLOCK.replace("self.a(x).relu()", "x.view(1, 2, 3, 4)"), "densenet")
        with self.assertRaises(LessonError):
            parse_model(DENSE_BLOCK.replace("(3, 1, 1,", "(4, 1, 1,"), "densenet")


RNN_MODEL = """import torch
from torch import nn

class StackedBiRNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.low = nn.RNN(2, 2, batch_first=True, bidirectional=True, bias=False)
        self.high = nn.RNN(4, 2, batch_first=True, bidirectional=True, bias=False)
        self.head = nn.Linear(4, 1, bias=False)

    def forward(self, x):
        first, _ = self.low(x)
        second, final = self.high(first)
        return self.head(second)
"""


class RecurrentRunnerTest(unittest.TestCase):
    def test_both_directions_match_explicit_scans_and_gradients(self):
        result = run_rnn(RNN_MODEL, True)
        self.assertTrue(result["ok"], result)
        self.assertIn("(1, 3, 2) → (1, 3, 1)", result["lines"][1])
        self.assertIn("两层双向权重", result["lines"][-1])

    def test_tuple_indexing_and_unpacked_results_equivalent(self):
        variant = RNN_MODEL.replace("first, _ = self.low(x)", "first = self.low(x)[0]")
        variant = variant.replace("second, final = self.high(first)", "second = self.high(first)[0]")
        self.assertEqual(run_rnn(variant, True), run_rnn(RNN_MODEL, True))

    def test_rejects_final_state_or_bypassed_upper_sequence(self):
        with self.assertRaisesRegex(LessonError, "每个时间位"):
            run_rnn(RNN_MODEL.replace("self.head(second)", "final"), True)
        bypass = run_rnn(RNN_MODEL.replace("self.head(second)", "self.head(first)"), True)
        self.assertFalse(bypass["ok"])
        self.assertIn("逐位置预测不符", bypass["lines"][-1])
        with self.assertRaisesRegex(LessonError, "把逐位置序列取出来"):
            run_rnn(RNN_MODEL.replace("first, _ = self.low(x)", "first = self.low(x)"), False)

    def test_configuration_and_operations_are_bounded(self):
        for snippet,edit in (
            ("batch_first=True","batch_first=False"),
            ("bidirectional=True","bidirectional=False"),
            ("nn.RNN(4, 2,","nn.RNN(8, 2,"),
            ("first, _ = self.low(x)","first = self.low(x)[2]"),
            ("first, _ = self.low(x)","first, first = self.low(x)"),
            ("first, _ = self.low(x)","first, _ = self.low(x.view(1,3,2))"),
        ):
            with self.subTest(edit=edit),self.assertRaises(LessonError):
                parse_model(RNN_MODEL.replace(snippet,edit,1),"rnn")


class RunnerTest(unittest.TestCase):
    def test_public_sample_matches_animation(self):
        result = run(MODEL, False)
        self.assertTrue(result["ok"])
        self.assertIn("ŷ=0.52880", result["lines"][1])
        self.assertIn("0.03677 → 0.02019", result["lines"][2])

    def test_alternative_equivalent_activation(self):
        relu = MODEL.replace("torch.relu(self.hidden(x))", "self.hidden(x).relu()")
        self.assertTrue(run(relu, True)["ok"])
        relu_layer = MODEL.replace("        self.out =", "        self.activation = nn.ReLU()\n        self.out =").replace("torch.relu(", "self.activation(")
        self.assertTrue(run(relu_layer, True)["ok"])

    def test_batch_check_detects_missing_activation(self):
        result = run(MODEL.replace("torch.relu(self.hidden(x))", "self.hidden(x)"), True)
        self.assertFalse(result["ok"])
        self.assertIn("多样本", result["lines"][-1])

    def test_syntax_and_shape_report(self):
        with self.assertRaises(LessonError) as error:
            parse_model(MODEL.replace("def forward(self, x):", "def forward(self, x)"))
        self.assertEqual(error.exception.line, 10)
        self.assertEqual(error.exception.hint, "syntax")
        with self.assertRaisesRegex(LessonError, "2→2") as wrong:
            parse_model(MODEL.replace("nn.Linear(2, 2)", "nn.Linear(2, 3)"))
        self.assertEqual(wrong.exception.hint, "shapes")
        with self.assertRaises(LessonError) as missing_init:
            parse_model(MODEL.replace("        super().__init__()\n", ""))
        self.assertEqual(missing_init.exception.hint, "setup")
        with self.assertRaises(LessonError) as incomplete:
            parse_model(MODEL.replace("        self.out = nn.Linear(2, 1)\n", ""))
        self.assertIsNone(incomplete.exception.hint)

    def test_rejects_outside_lesson_scope(self):
        for bad in ["print('hello')\n" + MODEL, MODEL.replace("return self.out(h)", "return torch.zeros(1)"),
                    MODEL.replace("return self.out(h)", "while True: pass"), " " * 12001]:
            with self.subTest(source=bad[:24]), self.assertRaises(LessonError):
                parse_model(bad)


class CNNRunnerTest(unittest.TestCase):
    def test_actual_cpu_batch_and_gradients(self):
        result = run_cnn(CNN_MODEL, True)
        self.assertTrue(result["ok"])
        self.assertIn("[1, 1, 5, 5] → (1, 3)", result["lines"][1])
        self.assertIn("卷积核", result["lines"][-1])

    def test_reports_wrong_model_without_an_answer(self):
        no_activation = CNN_MODEL.replace("self.detector(x).relu()", "self.detector(x)")
        result = run_cnn(no_activation, True)
        self.assertFalse(result["ok"])
        self.assertIn("输出不符", result["lines"][-1])

    def test_only_supports_the_expected_spatial_axes(self):
        with self.assertRaises(LessonError) as failure:
            run_cnn(CNN_MODEL.replace("dim=(-2, -1)", "dim=(-2, -3)"), False)
        self.assertEqual(failure.exception.hint, "pool")
        self.assertTrue(failure.exception.line)
        with self.assertRaisesRegex(LessonError, "卷积层") as failure:
            run_cnn(CNN_MODEL.replace("kernel_size=3", "kernel_size=7"), False)
        self.assertEqual(failure.exception.hint, "kernel")
        with self.assertRaises(LessonError) as failure:
            run_cnn(CNN_MODEL.replace("nn.Conv2d(1, 2", "nn.Conv2d(2, 2"), False)
        self.assertEqual(failure.exception.hint, "channels")
        with self.assertRaises(LessonError) as failure:
            run_cnn(CNN_MODEL.replace("1, 2, kernel_size=3", "2, 4, kernel_size=5"), False)
        self.assertIsNone(failure.exception.hint)

    def test_positional_forms_and_exercise_specific_layer_boundary(self):
        alt = CNN_MODEL.replace("kernel_size=3", "3").replace("dim=(-2, -1)", "(-1, -2)")
        self.assertTrue(run_cnn(alt, True)["ok"])
        with self.assertRaises(LessonError):
            parse_model(CNN_MODEL, "resnet")
        with self.assertRaises(LessonError):
            parse_model(MODEL.replace("nn.Linear(2, 2)", "nn.Conv2d(1, 2, 3)"))


class ResNetRunnerTest(unittest.TestCase):
    def test_actual_cpu_basicblock_with_eval_batchnorm(self):
        result = run_resnet(RES_BLOCK, True)
        self.assertTrue(result["ok"])
        self.assertIn("固定 BN", result["lines"][2])
        self.assertIn("BN 参数的梯度一致", result["lines"][-1])

    def test_omitted_skip_or_wrong_activation_detected(self):
        for code in [RES_BLOCK.replace("r + x", "r"), RES_BLOCK.replace("torch.relu(r + x)", "r.relu() + x")]:
            with self.subTest(code=code[-80:]):
                self.assertFalse(run_resnet(code, True)["ok"])

    def test_shape_and_supported_constructors(self):
        with self.assertRaisesRegex(LessonError, "padding=1"):
            run_resnet(RES_BLOCK.replace("padding=1", "padding=0"), False)
        with self.assertRaisesRegex(LessonError, "2 个通道"):
            run_resnet(RES_BLOCK.replace("BatchNorm2d(2)", "BatchNorm2d(4)"), False)
        with self.assertRaises(LessonError):
            parse_model(RES_BLOCK, "cnn")
        with self.assertRaises(LessonError):
            parse_model(RES_BLOCK, "densenet")


if __name__ == "__main__":
    unittest.main()
