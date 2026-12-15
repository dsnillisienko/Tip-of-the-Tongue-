import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.neural_core import (
    fuse,
    head_tail,
    passages_to_films,
    rerank_prefix,
    rewrite_query,
    window_ranges,
)
from src.neural_pipeline import cp2, run_models


class Retrieval(unittest.TestCase):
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

    def test_control_candidates_and_paired_metrics(self):
        from src.bm25 import BM25, build_index
        from src.neural_controls import controls, score_controls

        ids = np.array([1, 2, 3])
        plots = ["a boat went home", "the paper boat", "at home"]
        cfg = dict(stopwords="a the", k1=1.5, b=0.75)
        qs, lex, targets = controls(ids, plots, cfg, [(2, "a paper boat", "paper", "metal")])
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            build_index(zip(map(int, ids), plots), root)
            idx = BM25(root, 1.5, 0.75)
            for q, s in qs.items():
                for j, drop in enumerate([(), {"a", "the"}]):
                    np.testing.assert_equal(ids[lex[q][j]], idx.search(s, drop, full=True)[0])
            runs = {
                k: np.stack([lex[q][1] for q in qs])
                for k in (
                    "B0",
                    "B1",
                    "D0-prefix",
                    "Dmean",
                    "D1-MaxP",
                    "Hybrid-RRF",
                    "CE@20",
                    "CE@100",
                )
            }
            np.savez(root / "full-rankings.npz", film_ids=ids, query_ids=list(qs), **runs)
            score_controls(root, targets)
            self.assertEqual(len((root / "controlled_paired.csv").read_text().splitlines()), 25)

    def test_notebook_stops_on_absent_export(self):
        from unittest.mock import patch

        base = Path(__file__).resolve().parents[1]
        nb = json.loads((base / "notebooks/02_neural_kaggle.ipynb").read_text())
        with tempfile.TemporaryDirectory() as t, patch.dict(os.environ, {"TOT_INPUT": t}):
            scope = {}
            for c in nb["cells"]:
                if c["cell_type"] != "code":
                    continue
                if "EMBEDDED_STATE = None" in "".join(c["source"]):
                    exec("".join(c["source"]), scope)
                    continue
                with self.assertRaisesRegex(ValueError, "Нужен один JSON"):
                    exec("".join(c["source"]), scope)
                break

    def test_missing_judgments(self):
        with tempfile.TemporaryDirectory() as t:
            a = Path(t)
            (a / "data/queries").mkdir(parents=True)
            (a / "data/queries/split.jsonl").write_text("")
            with self.assertRaisesRegex(ValueError, "Нет разметки"):
                cp2(a, None, a / "out")

    @unittest.skipUnless(os.getenv("TOT_TEST_MODELS"), "Requires the two pinned local models")
    def test_real_weights_on_synthetic_scenes(self):
        with tempfile.TemporaryDirectory() as t:
            a = Path(t)
            out = a / "out"
            (a / "models").symlink_to(Path(os.environ["TOT_TEST_MODELS"]).resolve())
            (a / "model_sources.json").write_text("{}")
            (a / "manifest.json").write_text("{}")
            d = a / "data/queries"
            d.mkdir(parents=True)
            qs = ["toy-%02d" % n for n in range(20)]
            texts = {q: "A painter discovers an old letter. Maybe the paper was blue." for q in qs}
            rows = [
                {"qid": q, "split": "test", "pool": ["1", "2"], "candidate_id": "1"} for q in qs
            ]
            (d / "split.jsonl").write_text("\n".join(map(json.dumps, rows)))
            (d / "texts.json").write_text(json.dumps(texts))
            ids = np.arange(1, 5)
            np.savez(
                a / "lexical.npz", film_ids=ids, qids=qs, ranks=np.tile(np.arange(4), (20, 3, 1))
            )
            state = {
                "version": 1,
                "answers": {q: {"status": "yes", "grades": {"1": 2, "2": 0}} for q in qs},
            }
            ids, texts, lex, grades, rows = cp2(a, state, out)
            plots = [
                "There was a river. " * 90 + "A painter found a letter.",
                "The pilot went home.",
                "A red rose.",
                "A paper boat.",
            ]

            q = qs[0]
            args = (
                a,
                out,
                ids,
                plots,
                [(x, "") for x in plots],
                {q: texts[q]},
                lex,
                {q: grades[q]},
                rows,
                "cpu",
            )
            s = run_models(*args)
            self.assertEqual(len(s), 16)
            with np.load(out / "full-rankings.npz") as r:
                for k in r["systems"]:
                    np.testing.assert_equal(np.sort(r[k], axis=1), [np.arange(4)])
            from tools.evaluate_extended_pool import evaluate_pool
            from tools.ivf_benchmark import run

            filled = out / "filled.csv"
            import csv

            with (out / "pool_extension.csv").open() as src, filled.open("w") as dest:
                reader = csv.DictReader(src)
                writer = csv.DictWriter(dest, reader.fieldnames)
                writer.writeheader()
                for r in reader:
                    r["grade"] = "0"
                    writer.writerow(r)
            qrels = (out / "cp2/qrels.tsv").read_text().splitlines()
            (out / "cp2/qrels.tsv").write_text(
                "\n".join([qrels[0]] + [r for r in qrels[1:] if r.split("\t")[0] == q]) + "\n"
            )
            evaluate_pool(out, filled)
            self.assertTrue((out / "metrics_expanded_pool.csv").is_file())

            (out / "cp2/queries.json").write_text(json.dumps([q]))
            self.assertEqual(run(out, nlist=2)[-1]["window_recall10"], 1.0)
            before = {p: p.stat().st_mtime_ns for p in out.glob("cache/**/*.npy")}
            self.assertTrue(before)
            run_models(*args)
            self.assertEqual(before, {p: p.stat().st_mtime_ns for p in before})
