import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from src.corpus import DATA, RESULTS, load_split, read_json
from src.judgments import select_test
from tools.final_table import hit_changes, randomization, read_grades, validate
from tools.movie_diagnostics import read, summarize
from tools.selected import NAMES
from tools.show_results import collect


class FinalTests(unittest.TestCase):
    def test_hit_changes(self):
        positions = [
            {"B1": 11, "triple-z": 10},
            {"B1": 10, "triple-z": 10},
            {"B1": 3, "triple-z": 11},
            {"B1": 40, "triple-z": 20},
            {"B1": 50, "triple-z": 21},
        ]
        gained, available = hit_changes(positions)
        self.assertEqual(gained, positions[:1])
        self.assertEqual(available, 2)

    def test_reranking_limit(self):
        with (RESULTS / "final/positions.csv").open() as f:
            rows = [{k: int(row[k]) for k in NAMES} for row in csv.DictReader(f)]
        gained, available = hit_changes(rows)
        self.assertEqual(len(gained), 6)
        self.assertEqual(sum(r["base-z"] > 10 for r in gained), 4)
        self.assertEqual(sum(r["base-z"] == 11 for r in gained), 3)
        self.assertEqual(available, 1)

    def test_randomization(self):
        a = randomization([0, 1, 1, 1])
        self.assertEqual(a["sign_patterns"], 8)
        self.assertEqual(a["p_two_sided"], 0.25)
        self.assertEqual(randomization([0, 0])["p_two_sided"], 1)
        self.assertEqual(randomization([-1, 1])["p_two_sided"], 1)

    def test_judgment_sources(self):
        with (DATA / "judgments/audit.tsv").open() as f:
            audit = list(csv.DictReader(f, delimiter="\t"))
        with (DATA / "judgments/qrels.tsv").open() as f:
            qrels = list(csv.DictReader(f, delimiter="\t"))
        self.assertEqual([{k: row[k] for k in qrels[0]} for row in audit], qrels)
        self.assertEqual(sum(row["source"] == "ai_initial" for row in audit), 466)
        self.assertEqual(sum(row["source"] == "ai_extension" for row in audit), 668)

    def test_bad_grades(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "qrels.tsv"
            for rows in ["a\t1\t2\na\t1\t0", "a\t1\t2\na\t2\t2", "a\t1\t0", "a\t1\t2\na\t2\t-1"]:
                p.write_text("qid\tmovie_id\tgrade\n" + rows)
                with self.assertRaises(ValueError):
                    read_grades(p)

    def test_pool(self):
        grades = read_grades(DATA / "judgments/qrels.tsv")
        base = select_test(read_json(DATA / "judgments/decisions.json"), load_split(), 30)
        with np.load(RESULTS / "selected/rankings.npz") as f:
            qids = f["qids"].tolist()
            ids, ranks = f["ids"], f["rankings"]
            self.assertEqual(f["systems"].tolist(), NAMES)
            validate(grades, base, qids, ids, ranks)
        self.assertEqual(len(qids), 30)
        for q, run in zip(qids, ranks):
            self.assertEqual(set(grades[q]), set(base[q]) | set(ids[run[:, :10]].ravel()))
        self.assertEqual(sum(map(len, grades.values())), 1134)
        with (DATA / "judgments/extension.csv").open() as f:
            additional = {
                (r["qid"], int(r["movie_id"])): int(r["grade"]) for r in csv.DictReader(f)
            }
        self.assertEqual(
            additional,
            {(q, i): v for q, d in grades.items() for i, v in d.items() if i not in base[q]},
        )

    def test_scores(self):
        def table(folder):
            with (RESULTS / folder / "metrics.csv").open() as f:
                return {r["system"]: r for r in csv.DictReader(f)}

        main = table("final")
        with (RESULTS / "final/per-query.csv").open() as f:
            details = list(csv.DictReader(f))
        self.assertEqual(len(details), 150)
        binary = table("final/target-only")
        for name in NAMES:
            self.assertEqual(float(main[name]["judged_at_10"]), 1)
            for metric in ("nDCG@10", "MAP", "MRR", "Hit@10", "target_MRR"):
                scores = [float(r[metric]) for r in details if r["system"] == name]
                self.assertEqual(len(scores), 30)
                self.assertAlmostEqual(float(main[name][metric]), sum(scores) / len(scores))
            self.assertAlmostEqual(float(main[name]["target_MRR"]), float(binary[name]["MRR"]))


class MaterialTests(unittest.TestCase):
    def test_replay(self):
        source = RESULTS / "movies-v5"
        rows = read(source / "all-ranks.csv")
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "coverage.csv").write_bytes((source / "coverage.csv").read_bytes())
            summarize(folder, rows)
            self.assertEqual(read(folder / "all-summary.csv"), read(source / "all-summary.csv"))
            self.assertEqual(len(read(folder / "paired.csv")), 4320)
            self.assertTrue(read(folder / "changes.csv"))
            rows[4]["triple-z"] = 0
            with self.assertRaises(ValueError):
                summarize(folder, rows)

    def test_demo(self):
        with (RESULTS / "final/positions.csv").open() as f:
            ranks = {r["qid"]: r for r in csv.DictReader(f)}

        rows = sorted((DATA / "queries/test.jsonl").read_text().splitlines())
        answers = [json.loads(rows[i - 1]) for i in (3, 7, 13)]
        self.assertEqual([r["qid"] for r in answers], ["test-03", "test-08", "test-15"])
        titles = {str(json.loads(r)["target"]): ["", ""] for r in rows}
        examples = collect(titles)["examples"]
        self.assertEqual(len(examples), 30)
        for q in examples:
            self.assertEqual(len(q["runs"]), 5)
            for run, method in zip(q["runs"], NAMES):
                rank = int(ranks[q["qid"]][method])
                self.assertEqual(len(run["top"]), 10)
                self.assertEqual(rank, run["rank"])
                correct = [r[0] for r in run["top"] if r[1] == 2]
                self.assertEqual(correct, [q["target"]] if rank <= 10 else [])
