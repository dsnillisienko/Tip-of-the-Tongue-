import unittest

import numpy as np

from src.neural_core import reorder, zscore
from src.retrieval import MovieSearch, merge_scores, sparse_scores
from tools.build_splade import make_postings
from tools.compare_scenes import holm


class RetrievalTests(unittest.TestCase):
    def test_postings_empty_and_last_term(self):
        d = np.array([[0, 0, 4, 1], [2, 0, 4, 0], [0, 0, 0, 8]], np.float32)
        r, t = np.nonzero(d)
        index = make_postings(r, t, d[r, t], d.shape[1])
        for q in np.eye(d.shape[1], dtype=np.float32):
            np.testing.assert_allclose(sparse_scores(q, *index, len(d)), d @ q)

    def test_constant_scores(self):
        x = np.arange(6, dtype=float)
        np.testing.assert_allclose(merge_scores(x, x * 10 + 15, np.ones_like(x)), 2 * zscore(x))

    def test_ties_and_cutoff(self):
        order = np.array([7, 6, 11, 4])
        scores = np.array([0, 0, 1, 100])
        np.testing.assert_array_equal(reorder(order, scores, 3, False), [11, 7, 6, 4])
        np.testing.assert_array_equal(reorder(order, scores * 0, 3, True), order)

    def test_holm(self):
        np.testing.assert_allclose(holm([0.06, 0.01, 0.04, 0.91]), [0.12, 0.04, 0.12, 0.91])

    def test_empty_query(self):
        engine = MovieSearch.__new__(MovieSearch)
        for text in ["...", "1993", "I remember a movie", "фильм"]:
            with self.assertRaises(ValueError):
                engine.retrieve(text)

    def test_fragments(self):
        engine = MovieSearch.__new__(MovieSearch)
        engine.ids = np.array([22, 35])
        engine.starts = np.array([0, 2])
        engine.ends = np.array([2, 3])
        engine.spans = [(0, 4), (5, 10), (0, 3)]
        engine.plots = {22: "blue train", 35: "car"}
        order, scenes = engine.rerank(np.array([1, 0]), np.array([0.0, 1.0, 3.0]), "train", 0)
        self.assertEqual(scenes, {1: "car", 0: "train"})
        self.assertEqual(order.tolist(), [1, 0])
