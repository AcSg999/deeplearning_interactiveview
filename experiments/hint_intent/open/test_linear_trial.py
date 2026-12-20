import unittest

from linear_trial import answer, candidate, observe


class LinearTrialTest(unittest.TestCase):
    code = ("import torch as t\nfrom torch.nn import Linear as L\n"
            "src=t.zeros(2,4,5)\na=L(5,3)\nb=a(src)\n")

    def test_natural_question(self):
        h = answer("Why does the linear layer keep that time dimension?", self.code)
        self.assertEqual((h["line"], h["shape"], h["decision"]), (5, [2, 4, 3], "answer"))

    def test_wrong_and_ambiguous_targets(self):
        two = self.code+"again=a(src)\n"
        self.assertIsNone(candidate("What is the linear output shape?", two))
        self.assertEqual(candidate("What output shape does line 6 have?", two)["line"], 6)
        self.assertIsNone(candidate("What output shape does `src` have?", self.code))

    def test_last_axis_and_scalar(self):
        q = "What happens to the last dimension?"
        h = candidate(q, self.code.replace("2,4,5", "2,5,4"))
        self.assertEqual((h["input"],h["expect"],h["decision"]), ([2,5,4],5,"conflict"))
        case=self.code.replace("t.zeros(2,4,5)", "t.tensor(-.5)")
        self.assertEqual(candidate(q,case)["decision"], "conflict")

    def test_no_runtime_or_foreign_lookalike(self):
        for variant in (self.code.replace("torch.nn", "foreign"),
                        self.code.replace("a=L(5,3)", "a=L(5,3,dtype=custom)"),
                        self.code.replace("b=a(src)", "L=other\nb=a(src)"),
                        self.code.replace("b=a(src)", "src[0]=1\nb=a(src)"),
                        self.code.replace("b=a(src)", "if branch:\n    b=a(src)")):
            self.assertIsNone(observe(variant))

    def test_other_topic_not_answered_by_shape(self):
        for q in ("Does the gradient follow the time dimension in this linear layer?",
                  "Is the dtype of `b` float?",
                  "What shape comes out? Should I use an optimizer?"):
            self.assertIsNone(candidate(q,self.code))


if __name__ == "__main__":
    unittest.main()
