import csv
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.retrieval import load_passages
from tools.rebuild import dense
from tools.selected import NAMES, extend, report


class SelectedTests(unittest.TestCase):
    def test_missing_labels(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "labels.csv"
            for row in ["q,4,2", "q,4,", "q,4,1\nq,4,1", "q,2,0", ""]:
                path.write_text("qid,movie_id,grade\n" + row)
                with self.assertRaises(ValueError):
                    extend({"q": {2: 2}}, {("q", 4)}, path)

    def test_common_pool(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            path = out / "labels.csv"
            path.write_text("qid,movie_id,grade\nq,4,1\nq,5,0\n")
            runs = np.tile([0, 1, 2], (1, len(NAMES), 1))
            runs[0, 1] = [1, 0, 2]
            report({"q": "scene"}, {"q": {2: 2}}, np.array([2, 4, 5]), runs, out, path)
            with (out / "metrics.csv").open() as f:
                a, b, *_ = csv.DictReader(f)
            self.assertEqual(float(a["nDCG@10"]), 1.0)
            self.assertLess(float(b["nDCG@10"]), 1.0)
            self.assertEqual(float(b["MRR"]), 1.0)
            self.assertEqual(float(b["target_MRR"]), 0.5)
            self.assertEqual(float(b["judged_at_10"]), 1.0)

    def test_invalid_ranking(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                report(
                    {"q": "text"},
                    {"q": {2: 2}},
                    np.array([2, 4]),
                    np.zeros((1, len(NAMES), 2), dtype=int),
                    Path(d),
                )

    @unittest.skipUnless(os.getenv("TOT_TEST_MODELS"), "Local models required")
    def test_rebuild_dense(self):
        with tempfile.TemporaryDirectory() as d:
            ids = np.array([42, 100])
            dense(
                ids,
                ["Some words " * 200, "Last plot"],
                Path(os.environ["TOT_TEST_MODELS"]) / "encoder",
                Path(d),
                "cpu",
            )
            vectors, starts, spans = load_passages(Path(d), ids)
            self.assertEqual(len(starts), 2)
            self.assertGreater(starts[1], 1)
            self.assertEqual(len(spans), len(vectors))
            np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=2e-4)
