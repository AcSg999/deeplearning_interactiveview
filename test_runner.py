import unittest
from serve import LessonError, parse_model, run, run_cnn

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


if __name__ == "__main__":
    unittest.main()
