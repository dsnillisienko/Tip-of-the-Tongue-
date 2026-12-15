import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import reproduce
from src.corpus import read_json


class PipelineTest(TestCase):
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
