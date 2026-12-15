import csv
import json
import tempfile
import unittest
from pathlib import Path

from src.corpus import DATA, RESULTS
from tools import selected
from tools.movie_diagnostics import read, summarize
from tools.show_results import collect


class MaterialTests(unittest.TestCase):
    def test_replay(self):
        source = RESULTS / "movies-v5"
        rows = read(source / "all-ranks.csv")
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "coverage.csv").write_bytes((source / "coverage.csv").read_bytes())
            summarize(folder, rows)
            for name in ["all-summary.csv", "paired.csv", "changes.csv"]:
                self.assertEqual(read(folder / name), read(source / name))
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
            for run, method in zip(q["runs"], selected.NAMES):
                rank = int(ranks[q["qid"]][method])
                self.assertEqual(len(run["top"]), 10)
                self.assertEqual(rank, run["rank"])
                correct = [r[0] for r in run["top"] if r[1] == 2]
                self.assertEqual(correct, [q["target"]] if rank <= 10 else [])
