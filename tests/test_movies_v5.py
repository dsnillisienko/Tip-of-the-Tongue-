import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from movie_compare import rr
from movie_signals import key
from movie_sparse_scores import sparse_dot
from movie_windows import windows

from src.neural_core import fuse


class SearchChecks(unittest.TestCase):
    def test_term_postings(self):
        q = np.array([[2, 0, 3, 0], [0, 1, 3, 5]], dtype=np.float32)
        d = np.array([[3, 1, 0, 0], [4, 0, 2, 0], [0, 1, 0, 0]], dtype=np.float32)
        i, j = np.nonzero(d)
        self.assertTrue(np.allclose(sparse_dot(q, i, j, d[i, j], len(d)), q @ d.T))

    def test_fusion_agrees_with_core(self):
        rng = np.random.default_rng(20260605)
        for n in [14, 42306]:
            ids = rng.permutation(n)
            orders = [rng.permutation(n) for _ in range(3)]
            self.assertTrue(np.array_equal(rr(ids, *orders), fuse(orders, ids, depth=1000)))

    def test_avoid_crossing_movies(self):
        v = np.array([[1.0], [7.0], [3.0], [5.0], [5.0], [8.0]])
        q = np.array([[1.0]])
        index = windows(q, v, np.array([0, 1, 3]), np.array([1, 3, 6]), np.array([[2, 0, 1]]))
        self.assertEqual(index.tolist(), [[[5, 3, 4], [0, 0, 0], [1, 2, 2]]])

    def test_year_is_part_of_join_key(self):
        self.assertEqual(key(" The  Fly ", "1958-01"), key("the fly", "1958"))
        self.assertNotEqual(key("The Fly", "1986"), key("The Fly", "1958"))
