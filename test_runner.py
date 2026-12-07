import unittest
from serve import LessonError, parse_model, run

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
        with self.assertRaisesRegex(LessonError, "2→2"):
            parse_model(MODEL.replace("nn.Linear(2, 2)", "nn.Linear(2, 3)"))

    def test_rejects_outside_lesson_scope(self):
        for bad in ["print('hello')\n" + MODEL, MODEL.replace("return self.out(h)", "return torch.zeros(1)"),
                    MODEL.replace("return self.out(h)", "while True: pass"), " " * 12001]:
            with self.subTest(source=bad[:24]), self.assertRaises(LessonError):
                parse_model(bad)


if __name__ == "__main__":
    unittest.main()
