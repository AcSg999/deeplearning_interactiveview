import unittest

from gradient_graph_trial import answer, observe


class TargetGraphTest(unittest.TestCase):
    pre="import torch\ns = torch.tensor([.4,1.2], requires_grad=True)\n"
    def check(self, tail, decision, checkpoint, backward=True):
        result=observe(self.pre+tail,'loss')
        self.assertEqual((result['decision'],result['line'],result['backward_possible']),(decision,checkpoint,backward))

    def test_argmax_after_cast(self):
        self.check('a = s.argmax().float()\nloss = a.sum()','cut:argmax',3,False)

    def test_zero_is_not_absent(self):
        self.check('a = s.round()\nloss = a.sum()','zero:round',3)

    def test_live_branch_bypasses_break(self):
        self.check('a = s.argmax().float()\nloss = a + s.sum()','live:bypass',4)
        self.check('loss = s.sum() + s.round().sum()','live:bypass',3)

    def test_unrelated_metric(self):
        self.check('a = s.argmax().float()\nloss = s.sum()','live:selected',4)

    def test_detach_new_leaf(self):
        self.check('a = s.detach().requires_grad_()\nloss = a.sum()','new-leaf:detach',3)
        for tail in ['a = s.detach()\nb = a.requires_grad_()\nloss = a.sum()',
                     'a = torch.tensor([2.,3.],requires_grad=True)\nloss = s.sum()+a.detach().sum()']:
            self.assertIsNone(observe(self.pre+tail,'loss'))

    def test_do_not_guess(self):
        src=self.pre+'loss = s.argmax().float()'
        for q in ['What is the dtype of `loss`, not the gradient?','Why no grad at line 6?','Why is grad absent?']:
            self.assertEqual(answer(q,src)['kind'],'clarify')
        self.assertIsNone(observe(self.pre+'loss = s.argmax(dim=axis).float()','loss'))
