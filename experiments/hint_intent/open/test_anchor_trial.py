import unittest

from anchor_trial import grounded_location, route


class AnchorTrialTest(unittest.TestCase):
    def test_false_topic_when_other_binding_asked(self):
        code = "stop = x.detach()\nout = x\n"
        q = "Why is the encoder gradient disconnected from `out`?"
        self.assertEqual(route(q, code)["id"], "gradient-detach")
        self.assertEqual(route(q, code, anchored=True)["kind"], "clarify")

    def test_matching_name_and_line(self):
        code = "stop = (\n    x.detach()\n)\n"
        for line in (1, 2, 3):
            r = route(f"Why does the gradient detach for `stop` on line {line}?", code, anchored=True)
            self.assertEqual((r["id"], r["line"]), ("gradient-detach", 2))
        r = route("Why does the gradient detach for `stop` on line 4?", code, anchored=True)
        self.assertEqual(r["kind"], "clarify")

    def test_duplicate_or_comment_is_not_a_binding(self):
        answer = {"id": "gradient-detach", "line": 1}
        self.assertFalse(grounded_location("a=x.detach()\na=x", answer, "a", None))
        self.assertFalse(grounded_location("a=x.detach() # final", answer, "final", None))
        self.assertFalse(grounded_location("a=x.detach(); b=y.detach()", answer, "a", 1))

    def test_decline_and_shape_unchanged(self):
        draft = "import torch\na=torch.ones(2,1)\nb=torch.ones(2)\nz=a+b\n"
        self.assertEqual(route("Weather forecast?", draft, anchored=True)["kind"], "decline")
        self.assertEqual(route("What shape does `z` have?", draft, anchored=True)["shape"], [2, 2])


if __name__ == "__main__":
    unittest.main()
