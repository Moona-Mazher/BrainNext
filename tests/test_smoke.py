"""Run on the original UxLSTM environment once dependencies are available."""
import unittest
import numpy as np
import torch
from brainnext import BrainNext, BrainNextTask
from brainnext.data import preprocess_array

class Smoke(unittest.TestCase):
    def test_preprocessing(self):
        x=preprocess_array(np.arange(8**3).reshape(8,8,8))
        self.assertEqual(tuple(x.shape),(1,96,96,96))
        self.assertTrue(torch.isfinite(x).all())
        self.assertEqual(preprocess_array(np.ones((8,8,8))).abs().max().item(),0.)

    def test_architecture_and_heads(self):
        model=BrainNext().eval()
        with torch.inference_mode():
            x=torch.rand(1,1,96,96,96)
            self.assertEqual(tuple(model(x).shape),(1,320))
            self.assertEqual(tuple(BrainNextTask(model,"classification").eval()(x).shape),(1,2))
            self.assertEqual(tuple(BrainNextTask(model,"brain_age").eval()(x).shape),(1,1))

if __name__=="__main__":
    unittest.main()
