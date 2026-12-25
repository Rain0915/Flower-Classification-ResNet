import unittest

import torch
from experiment import build_model


class ModelTest(unittest.TestCase):
    def test_heads(self):
        for bn, dropout in [(False, False), (True, False), (False, True)]:
            model = build_model(5, dropout, .5, bn, False, pretrained=False)
            loss = torch.nn.functional.cross_entropy(
                model(torch.randn(2, 3, 64, 64)), torch.tensor([0, 4]))
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(all(p.grad is not None for p in model.fc.parameters()))
