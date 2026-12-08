import unittest

from shape_trial import broadcast, observe, shape_hint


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


if __name__ == "__main__":
    unittest.main()
