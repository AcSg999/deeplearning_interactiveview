import unittest

from backward_target_trial import anchor, answer


class TerminalBackwardTests(unittest.TestCase):
    pre="import torch\nz = torch.tensor([.2,1.1],requires_grad=True)\na = z.argmax().float()\nb = z.sum()\n"
    q="Why did backpropagation behave that way?"

    def test_counterfactual(self):
        for name,decision in [('a','cut:argmax'),('b','live:selected')]:
            ans=answer(self.q,self.pre+name+'.backward()')
            self.assertEqual((ans['target'],ans['decision'],ans['call_line']),(name,decision,5))

    def test_multiline_line_constraint(self):
        draft=self.pre+'a.backward(\n)'
        self.assertEqual(answer('Why no backward on line 6?',draft)['call_line'],5)
        self.assertEqual(answer('Why no backward on line 7?',draft)['kind'],'clarify')

    def test_ambiguous_entry(self):
        for addition in ['a.backward(); b.backward()', 'a.backward()\nb.backward()',
                         'if test:\n    a.backward()', 'a.backward(retain_graph=True)',
                         'x = 1; a.backward()', 'a.backward()\nb = z.sum()', 'z.backward()']:
            self.assertIsNone(anchor(self.pre+addition),addition)

    def test_no_named_override_or_scope_changes(self):
        draft=self.pre+'a.backward()'
        for q in ['Why did `b` fail to backward?', 'Not about gradients; what dtype do I see?',
                  'Which module contains backward?']:
            self.assertNotEqual(answer(q,draft).get('id'),'backward-target')
