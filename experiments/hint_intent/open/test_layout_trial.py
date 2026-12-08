import unittest

from layout_trial import answer, flat_without_copy, observe


class LayoutTrialTests(unittest.TestCase):
    base = "import torch\nx = torch.zeros(2, 3, 4)\nt = x.transpose(1, 2)\n"
    def case(self, suffix):
        return observe(self.base+suffix,"f")

    def test_distinguishes_view_vs_reshape(self):
        for op,expected in [('view','blocked'),('reshape','copy')]:
            got=self.case(f'f = t.{op}(-1)')
            self.assertEqual((got['decision'],got['stride']), (expected,[12,1,4]))
            self.assertEqual(got['numel'],24)
        self.assertEqual(self.case('f = t.view(42)')['decision'],'size')

    def test_squeezable_dimensions(self):
        self.assertTrue(flat_without_copy([4,1,2],[2,8,1]))
        self.assertFalse(flat_without_copy([4,2],[1,4]))
        self.assertTrue(flat_without_copy([1],[981]))
        self.assertTrue(flat_without_copy([4,2],[2,1]))

    def test_provenance_chain(self):
        got=self.case('u = t.transpose(-1, -2)\nf = u.view(24)')
        self.assertEqual((got['decision'],got['source']),('share','u'))
        got=self.case('u = t.contiguous()\nf = u.reshape(24)')
        self.assertEqual((got['decision'],got['source']),('share','u'))
        self.assertIsNone(self.case('t = t.contiguous()\nf = t.view(24)'))

    def test_contiguous_preserves_ignored_stride(self):
        got=observe("import torch\nx = torch.zeros(1,4,2)\nt = x.permute(1,0,2)\nu = t.contiguous()\nf = u.view(-1)",'f')
        self.assertEqual((got['decision'],got['stride']),('share',[2,8,1]))

    def test_clarify_conflicts_no_guess(self):
        src=self.base+'f = t.reshape(-1)'
        self.assertEqual(answer('Does `f` share storage after flattening?',src)['decision'],'copy')
        for q in ['Does `u` share storage after flattening?', 'Does line 2 flatten as a copy?', 'Do gradients reach `f`?']:
            self.assertEqual(answer(q,src)['kind'],'clarify')

    def test_does_not_execute_draft(self):
        self.assertIsNone(self.case("f = __import__('pathlib').Path('/tmp/layout-does-not-exist').touch()"))
        self.assertIsNone(self.case('u = t.view(42)\nf = x.view(-1)'))

    def test_malformed_dimensions_unsupported(self):
        for raw in ['f = t.reshape(2, 12)','f = t.reshape(size)','f = t.reshape(shape=(24,))',
                    'u = x.permute(1, 1, 1)\nf = u.reshape(-1)','u = t.transpose(0, 3)\nf = u.view(-1)']:
            self.assertIsNone(self.case(raw))
