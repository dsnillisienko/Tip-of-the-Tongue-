import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from dev_cascade import extract, maxsim, reorder


class CascadeTests(unittest.TestCase):
    text = "A giant cobra wakes. A boy escapes. The cobra eats a man."

    def test_extract_only_source_order(self):
        out, idx, status = extract(self.text, "3, 1, 3")
        self.assertEqual(out, "a giant cobra wakes. the cobra eats a man.")
        self.assertEqual(idx, [1, 3])
        self.assertEqual(status, "ok")

    def test_reject_invented_or_bad(self):
        for answer in ["0", "4", "1,2,3,4", "1,2,", "2, Titanic", "1\n2", ""]:
            out, idx, status = extract(self.text, answer)
            self.assertEqual(out, self.text)
            self.assertFalse(idx)
            self.assertNotEqual(status, "ok")

    def test_maxsim_mask_and_sum(self):
        q = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
        d = torch.tensor([[[-1.0, -3.0], [-2.0, -2.0], [5.0, 6.0]]])
        mask = torch.tensor([[True, True, False]])
        self.assertEqual(maxsim(q, d, mask).item(), -3)

    def test_rrf_tie_keep_prior(self):
        base = np.array([8, 3, 1, 7])
        scores = np.array([1.0, 2.0, 3.0, 4.0])
        self.assertEqual(reorder(base, scores, 2, True).tolist(), base.tolist())
        self.assertEqual(reorder(base, scores, 2, False).tolist(), [3, 8, 1, 7])

    def test_candidates_and_tail(self):
        rng = np.random.default_rng(20260605)
        for depth in [10, 20, 50, 100]:
            base = rng.permutation(125)
            scores = rng.standard_normal(100)
            for prior in [False, True]:
                new = reorder(base, scores, depth, prior)
                self.assertEqual(set(new[:depth]), set(base[:depth]))
                self.assertTrue(np.array_equal(base[depth:], new[depth:]))
