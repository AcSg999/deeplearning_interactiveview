import ast
import unittest

from shape_trial import broadcast, literal_shape, observe, shape_hint


class StaticShapeTest(unittest.TestCase):
    def test_shapes_and_zero_broadcast(self):
        self.assertEqual(broadcast((0, 1), (1, 3))["shape"], [0, 3])
        self.assertEqual(broadcast((2, 0), (2, 3))["conflict_from_right"], 1)
        self.assertEqual(broadcast((4, 1), ())["shape"], [4, 1])

    def test_receivers_and_binding_provenance(self):
        src = "from torch import zeros as create\nx = create(2, 1)\ny = create(2)\nz = x * y"
        self.assertEqual(observe(src, "z")["shape"], [2, 2])
        self.assertIsNone(observe(src.replace("x = ", "create = game\nx = "), "z"))
        self.assertIsNone(observe(src + "\nz=x-y", "z"))
        self.assertIsNone(observe(src.replace("x = create(2, 1)", "x = create(size=(2,1))"), "z"))

    def test_no_inference_for_unlinked_question(self):
        src = "import torch\nx=torch.ones(3)\ny=torch.ones(3,1)\np=x+y"
        for q in ("How large should my learning rate be? `p` is about shape.",
                  "What shape has `p`? Is this good?",
                  "Tell me about `p` vs `x` shapes?"):
            self.assertEqual(shape_hint(q, src)["kind"], "clarify")


    def test_literal_shape_does_not_execute_or_accept_ragged_values(self):
        parse = lambda s: ast.parse(s, mode="eval").body
        self.assertEqual(literal_shape(parse("[[-1.0], [+2]]")), (2, 1))
        self.assertEqual(literal_shape(parse("[[], []]")), (2, 0))
        for expr in ("[[1], [2, 3]]", "[[], [1]]", "[lookup()]", "-[2]", "[True]", "1e999"):
            self.assertIsNone(literal_shape(parse(expr)), expr)

    def test_unnamed_line_and_variable_must_agree_if_both_given(self):
        src = "from torch import tensor as make\na=make([1,2])\nb=make([[1],[2]])\nz=a+b"
        self.assertEqual(shape_hint("Which shape on line 4?", src)["shape"], [2, 2])
        self.assertEqual(shape_hint("Why shape of `b` on line 4?", src)["kind"], "clarify")
        self.assertEqual(shape_hint("Why shape on line 2 or line 4?", src)["kind"], "clarify")


if __name__ == "__main__":
    unittest.main()
