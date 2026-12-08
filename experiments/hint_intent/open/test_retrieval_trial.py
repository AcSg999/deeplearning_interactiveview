import unittest

from retrieval_trial import predict, syntax


class RetrievalTrialTest(unittest.TestCase):
    def test_same_question_different_source(self):
        q = "How do I change the axis order of the channels?"
        a = predict(q, "grid = inputs.permute(0, 3, 1, 2)", "evidence")
        b = predict(q, "grid = inputs.reshape(2, 3, 4, 5)", "evidence")
        c = predict(q, "# commentary\n\ngrid = inputs.permute(0, 3, 1, 2)", "evidence")
        self.assertEqual((a["id"], a["line"]), ("axis-order", 1))
        self.assertEqual(b["kind"], "clarify")
        self.assertEqual((c["id"], c["line"]), ("axis-order", 3))

    def test_ambiguous_and_untrusted_code(self):
        q = "Does eval mode change validation prediction across batches?"
        for code in ["a = a.train()\nb = b.eval()", "a.eval(\n", "a = 'model.eval()'",
                     "try:\n    a.eval()\nexcept Exception:\n    pass",
                     "malicious = __import__('pathlib').Path('/dev/null').read_text()"]:
            self.assertEqual(predict(q, code, "evidence")["kind"], "clarify", code)
        self.assertEqual(syntax("a = downstream(a.eval())"), {})

    def test_many_keywords_dont_create_draft_evidence(self):
        q = " ".join(["permute axis channel order"] * 30)
        self.assertEqual(predict(q, "", "evidence")["kind"], "clarify")
        self.assertEqual(predict(q, "", "bm25")["kind"], "answer")


    def test_scoped_draft_doesnt_harvest_unrelated_methods(self):
        question = "How do I change the tensor channel axis order?"
        shell = "class Net(nn.Module):\n    def helper(self, x):\n        return x.permute(0, 3, 1, 2)\n    def forward(self, x):\n        return "
        real = predict(question, shell + "x.transpose(1, 3)", "scoped")
        self.assertEqual((real["id"], real["line"]), ("axis-order", 5))
        self.assertEqual(predict(question, shell + "x", "scoped")["kind"], "clarify")

    def test_scoped_draft_conservatively_rejects_complex_regions(self):
        for code in ("def f(t):\n    return t\n    t.item()",
                     "class Net(nn.Module):\n    @decorate\n    def forward(self, t):\n        return t.item()",
                     "class Net(nn.Module):\n    def forward(self, t):\n        return t.item()\n    def forward(self, t):\n        return t",
                     "def f(t):\n    if active: t.item()\n    return t"):
            self.assertEqual(syntax(code, scope=True), {}, code)


if __name__ == "__main__":
    unittest.main()
