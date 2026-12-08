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


if __name__ == "__main__":
    unittest.main()
