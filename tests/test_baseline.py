import io
import json
import math
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest.mock import patch

import reproduce
from src.bm25 import BM25, build_index, idf, query_terms, term_weight, tokenize
from src.corpus import load_split, read_json
from src.judgments import select_test
from src.metrics import (
    aggregate,
    average_precision,
    evaluate,
    ndcg_at_k,
    reciprocal_rank,
    target_metrics,
)


class IndexTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        build_index([(4, "red red sun"), (2, "red sun"), (8, "moon")], self.folder)
        self.engine = BM25(self.folder)

    def test_tokenization(self):
        self.assertEqual(tokenize("Sci-Fi, 1994: A_B"), ["sci", "fi", "1994", "a", "b"])
        self.assertEqual(query_terms("The SUN the sun", {"the"}), ["sun"])

    def test_lab_formula(self):
        ranking, scores = self.engine.search("red")
        self.assertEqual(ranking, [4, 2])
        self.assertAlmostEqual(scores[2], math.log(1.6))
        self.assertAlmostEqual(scores[4], math.log(1.6) * 5 / (2 + 1.5 * 1.375))
        self.assertGreater(idf(3, 1), idf(3, 2))

    def test_length_and_saturation(self):
        self.assertGreater(term_weight(1, 1, 2, 1, 1.5, 0.75), term_weight(1, 5, 2, 1, 1.5, 0.75))
        self.assertLess(term_weight(100, 2, 2, 1, 1.5, 0.75), 2.5)

    def test_query_duplicates_and_unknown(self):
        self.assertEqual(self.engine.search("RED red unknown"), self.engine.search("red"))
        self.assertEqual(self.engine.search("moon", {"moon"}), ([], {}))
        self.assertEqual(self.engine.search("??"), ([], {}))

    def test_ties_and_tail(self):
        e = BM25(self.folder, b=0)
        self.assertEqual(e.search("sun", full=True)[0], [2, 4, 8])
        self.assertEqual(e.search("missing", full=True)[0], [2, 4, 8])

    def test_explain(self):
        ids, scores = self.engine.search("red sun")
        parts = self.engine.explain("red sun", ids)
        for i in ids:
            self.assertAlmostEqual(sum(t[-1] for t in parts[i]), scores[i])

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            build_index([(7, "x"), (7, "y")], self.folder)
        with self.assertRaises(ValueError):
            build_index([], self.folder)
        with self.assertRaises(ValueError):
            BM25(self.folder, b=2)


class MetricTest(unittest.TestCase):
    def test_known_example(self):
        m = evaluate([9, 1, 2], {1: 1, 2: 2, 9: 0})
        self.assertAlmostEqual(m["nDCG@10"], (1 / math.log2(3) + 3 / 2) / (3 + 1 / math.log2(3)))
        self.assertAlmostEqual(m["MAP"], (1 / 2 + 2 / 3) / 2)
        self.assertEqual(m["MRR"], 1 / 2)
        self.assertEqual(m["target_MRR"], 1 / 3)
        self.assertEqual(m["Hit@1"], 0)
        self.assertEqual(m["Hit@10"], 1)

    def test_empty_missing_unjudged(self):
        self.assertEqual(ndcg_at_k([], {9: 0}), 0)
        self.assertEqual(reciprocal_rank([1, 2], {9: 2}), 0)
        self.assertEqual(average_precision([1], {1: 1, 2: 2}), 0.5)
        self.assertEqual(average_precision([1], {}), 0)
        self.assertEqual(target_metrics([], 1)["target_MRR"], 0)
        self.assertEqual(ndcg_at_k([5, 1], {1: 2}, k=1), 0)

    def test_macro(self):
        self.assertEqual(aggregate([{"MRR": 1}, {"MRR": 0}]), {"MRR": 0.5})

    def test_ambiguous_metrics(self):
        for ranking, grades in [([1, 1], {1: 2}), ([1], {1: 1}), ([1, 2], {1: 2, 2: 2})]:
            with self.assertRaises(ValueError):
                evaluate(ranking, grades)


class ExportTest(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(qid=f"test-{n:02}", split="test", pool=["1", "2"], candidate_id="2")
            for n in range(1, 22)
        ]
        self.answers = {r["qid"]: {"status": "yes", "grades": {"1": 0, "2": 2}} for r in self.rows}
        self.state = {"version": 1, "answers": self.answers}

    def test_reserve(self):
        self.answers["test-01"] = {"status": "no", "grades": {}, "note": "wrong version"}
        selected = select_test(self.state, self.rows, 20)
        self.assertEqual(len(selected), 20)
        self.assertEqual(selected["test-21"], {1: 0, 2: 2})
        self.assertNotIn("test-01", selected)

    def test_partial_does_not_skip_to_easier_examples(self):
        del self.answers["test-01"]["grades"]["1"]
        with self.assertRaisesRegex(ValueError, "CP2"):
            select_test(self.state, self.rows, 20)

    def test_invalid_export(self):
        for grades in ({"1": True}, {"1": 2}, {"1": 3}, {"99": 1}, {"2": 1}):
            self.answers["test-01"]["grades"] = grades
            with self.assertRaises(ValueError):
                select_test(self.state, self.rows, 20)

    def test_disjoint(self):
        rows = load_split()
        self.assertEqual(len(rows), 80)
        self.assertEqual(len({r["candidate_id"] for r in rows}), 80)
        self.assertEqual(sum(len(x["pool"]) for x in rows[:30]), 458)


class PipelineTest(unittest.TestCase):
    def test_complete_export_to_report(self):
        docs = [(i, f"film number{i}") for i in range(1, 21)]
        seed = 20260605
        rng = Random(seed)
        rows, texts, answers = [], {}, {}
        for i, text in docs:
            qid = f"test-{i:02}"
            texts[qid] = text
            pool = sorted([i] + [j for j in range(1, 21) if j != i][:9])
            rng.shuffle(pool)
            rows.append(
                {"qid": qid, "candidate_id": str(i), "split": "test", "pool": list(map(str, pool))}
            )
            answers[qid] = dict(status="yes", grades={str(j): 2 if i == j else 0 for j in pool})
        selected = [{k: v for k, v in row.items() if k != "pool"} for row in rows]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "fixture.json"
            src.write_text(json.dumps({"version": 1, "answers": answers}), encoding="utf-8")
            with patch.multiple(
                reproduce,
                RESULTS=root,
                INDEX=root / "index",
                SOURCES={},
                load_split=lambda: rows,
                prepare_sources=lambda: None,
                prepare_queries=lambda _: texts,
                plots=lambda: docs,
                titles=lambda: [],
                sample=lambda *_: (selected, Random(seed)),
            ):
                with redirect_stdout(io.StringIO()):
                    reproduce.experiment(src, 20)
            (out,) = (root / "cp2-20").iterdir()
            self.assertEqual(len((out / "qrels_cp2.tsv").read_text().splitlines()), 201)
            self.assertEqual(read_json(out / "queries.json"), texts)
            for m in read_json(out / "metrics.json").values():
                self.assertEqual(m["nDCG@10"], 1.0)
                self.assertEqual(m["MAP"], 1.0)
                self.assertEqual(m["MRR"], 1.0)
