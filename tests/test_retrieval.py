import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from src import features as audit
from src.bm25 import build_index, idf, term_weight
from src.metrics import paired
from src.neural_core import (
    fuse,
    head_tail,
    passages_to_films,
    reorder,
    rerank_prefix,
    rewrite_query,
    window_ranges,
    zscore,
)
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


class NeuralTests(unittest.TestCase):
    def test_passages(self):
        self.assertEqual(list(window_ranges(8, 4, 1)), [(0, 4), (3, 7), (6, 8)])
        scores, best = passages_to_films(np.array([0.3, 0.8, 0.8, 0.1]), np.array([0, 3]))
        np.testing.assert_equal(best, [1, 3])
        np.testing.assert_equal(scores, [0.8, 0.1])

    def test_head_tail(self):
        tokens = list(range(8))
        self.assertEqual(head_tail(tokens, 1), [0])
        self.assertEqual(head_tail(tokens, 5), [0, 1, 2, 6, 7])
        self.assertEqual(head_tail(tokens, 8), tokens)
        with self.assertRaises(ValueError):
            head_tail(tokens, 0)

    def test_order(self):
        ix = np.arange(4)
        r = fuse([ix, ix[::-1]], ix, depth=2)
        self.assertEqual(set(r), set(ix))
        np.testing.assert_equal(rerank_prefix(ix, [1, 2], 2), [1, 0, 2, 3])
        self.assertEqual(head_tail(list(range(8)), 4), [0, 1, 6, 7])
        self.assertEqual(
            rewrite_query("A detective finds a letter. Maybe it was blue."),
            "A detective finds a letter.",
        )


class AuditTests(unittest.TestCase):
    def test_hedged_content(self):
        self.assertEqual(
            audit.content("I think a ghost followed a driver. Please help!"),
            ["ghost", "followed", "driver"],
        )
        self.assertEqual(
            audit.content("Maybe a train. Movies that I have already tried. Titanic"),
            ["train"],
        )

    def test_merged_df(self):
        with TemporaryDirectory() as d:
            build_index([(1, "stalking stalked"), (2, "stalked"), (3, "apple")], Path(d))
            stem, posts = audit.prepare_postings(np.array([1, 2, 3]), ["stalking"], Path(d))
            arr = audit.lexical(["#" + stem("stalking")], posts, np.array([2, 1, 1]))
            self.assertAlmostEqual(arr[0], term_weight(2, 2, 4 / 3, idf(3, 2), 1.5, 0.75))
            self.assertGreater(arr[1], 0)
            self.assertEqual(arr[2], 0)

    def test_paired(self):
        self.assertEqual(paired([dict(a=1, b=21)] * 3, "a", "b", 10)["p_exact"], 0.25)
        self.assertEqual(paired([dict(a=1, b=2)], "a", "b", 10)["p_exact"], 1.0)

    def test_missing_kaggle_pack(self):
        import os
        from unittest.mock import patch

        nb = Path(__file__).resolve().parents[1] / "notebooks/04_kaggle_search.ipynb"
        cell = next(c for c in json.loads(nb.read_text())["cells"] if c["cell_type"] == "code")
        with TemporaryDirectory() as folder, patch.dict(os.environ, {"MOVIE_INPUT": folder}):
            with self.assertRaisesRegex(ValueError, "search.moviepack"):
                exec("".join(cell["source"]), {})

    def test_sparse_dot(self):
        q = np.array([[2, 0, 3, 0], [0, 1, 3, 5]], dtype=np.float32)
        d = np.array([[3, 1, 0, 0], [4, 0, 2, 0], [0, 1, 0, 0]], dtype=np.float32)
        i, j = np.nonzero(d)
        index = make_postings(i, j, d[i, j], d.shape[1])
        np.testing.assert_allclose([sparse_scores(row, *index, len(d)) for row in q], q @ d.T)

    def test_full_ivf(self):
        from tools.ivf_benchmark import run

        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            vectors = np.eye(4, dtype=np.float32)
            folder = path / "cache/toy/passages"
            folder.mkdir(parents=True)
            np.save(folder / "0.npy", vectors)
            np.save(path / "query_vectors.npy", vectors[:1])
            np.savez(path / "passage-map.npz", starts=[0, 2], film_ids=[22, 35])
            (path / "environment.json").write_text('{"cache_key":"toy"}')
            (path / "query_order.json").write_text('["test"]')
            (path / "cp2").mkdir()
            (path / "cp2/queries.json").write_text('["test"]')
            (path / "cp2/qrels.tsv").write_text("qid\tmovie_id\tgrade\ntest\t22\t2\n")
            stats = run(path, nlist=2)
            self.assertEqual(stats[-1]["window_recall10"], 1.0)
            self.assertEqual(stats[-1]["target_hit10"], 1.0)
