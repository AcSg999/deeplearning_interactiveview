import unittest

from retrieval_trial import explicit_request, predict, syntax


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


    def test_focus_uses_the_request_without_splitting_code_or_numbers(self):
        self.assertEqual(explicit_request("Output is 0.125. Why is x.item() a scalar?"),
                         "Why is x.item() a scalar")
        self.assertEqual(explicit_request("前面是背景，但我想问轴的顺序？"), "轴的顺序")
        self.assertEqual(explicit_request("Why the different shape, but which axis is C?"),
                         "which axis is C")
        self.assertIsNone(explicit_request("How does it work? Why did it change?"))

    def test_focus_is_an_experimental_abstention_not_a_false_line(self):
        q = "The gradients detach here. How do I use a data loader?"
        code = "def f(x):\n    a = x.detach()\n    return a"
        self.assertEqual(predict(q, code, "focus")["kind"], "clarify")
        q = "Why is the backward gradient detached from the graph?"
        self.assertEqual(predict(q, code, "focus")["line"], 2)


    def test_referent_uses_exact_observed_call_not_loose_api_keywords(self):
        q = "I called `logits.log_softmax(dim=-1)`. What happens here?"
        a = predict(q, "y = logits.log_softmax(dim = -1)", "referent")
        self.assertEqual((a["id"], a["line"]), ("scores-probabilities", 1))
        for s in ["y = other.log_softmax(dim=-1)", "y = logits.log_softmax(dim=0)",
                  "y = logits.log_softmax(dim=-1)\na = prev.softmax(1)",
                  "note = 'logits.log_softmax(dim=-1)'"]:
            self.assertEqual(predict(q, s, "referent")["kind"], "clarify")

    def test_referent_does_not_carry_excluded_or_unrelated_context(self):
        code = "model.train()"
        for q in ["I didn't mean `model.train()`. What happens here?",
                  "I called `model.train()`. What happens here? Is it correct?",
                  "I called `model.train()` before using `top.eval()`. What happens here?"]:
            self.assertEqual(predict(q, code, "referent")["kind"], "clarify")
        # This prototype must not mask a known weakness of the unchanged
        # lexical baseline: batch-size can accidentally score a mode card.
        q = "I called `model.train()`. How should I choose a batch size here?"
        self.assertEqual(predict(q, code, "referent"), predict(q, code, "focus"))
        self.assertNotIn("context", predict(q, code, "referent"))


if __name__ == "__main__":
    unittest.main()
