import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import diagnose_search as audit
from audit_summary import paired

from src.bm25 import build_index, idf, term_weight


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
        with TemporaryDirectory() as d, patch.object(audit, "INDEX", Path(d)):
            build_index([(1, "stalking stalked"), (2, "stalked"), (3, "apple")], Path(d))
            stem, posts = audit.prepare_postings(np.array([1, 2, 3]), ["stalking"])
            arr = audit.lexical(["#" + stem("stalking")], posts, np.array([2, 1, 1]))
            self.assertAlmostEqual(arr[0], term_weight(2, 2, 4 / 3, idf(3, 2), 1.5, 0.75))
            self.assertGreater(arr[1], 0)
            self.assertEqual(arr[2], 0)

    def test_paired(self):
        self.assertEqual(paired([dict(a=1, b=21)] * 3, "a", "b", 10)["p_exact"], 0.25)
        self.assertEqual(paired([dict(a=1, b=2)], "a", "b", 10)["p_exact"], 1.0)
