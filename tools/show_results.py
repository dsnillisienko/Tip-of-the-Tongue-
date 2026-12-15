import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.corpus import DATA, RESULTS, ROOT, read_json


def read_rows(path, delimiter=","):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def collect(titles):
    final = RESULTS / "final"
    scores = read_rows(final / "metrics.csv")
    pairs = read_rows(DATA / "judgments/audit.tsv", "\t")
    labels = {(row["qid"], int(row["movie_id"])): row for row in pairs}
    queries = [json.loads(s) for s in (DATA / "queries/test.jsonl").read_text().splitlines()]
    questions = {row["qid"]: row for row in queries}
    per_query = {(r["qid"], r["system"]): r for r in read_rows(final / "per-query.csv")}
    with np.load(RESULTS / "selected/rankings.npz") as f:
        methods, qids = f["systems"].tolist(), f["qids"].tolist()
        ids, ranks = f["ids"], f["rankings"]
    if methods != [r["system"] for r in scores] or set(qids) != set(questions):
        raise ValueError("Состав систем или запросов изменился")
    names = {}
    examples = []
    for qid, batch in zip(qids, ranks):
        q = questions[qid]
        target = q["target"]
        names[target] = titles[str(target)]
        runs = []
        for method, ix in zip(methods, batch):
            row = per_query[qid, method]
            rank = int(row["target_rank"])
            if ids[ix[rank - 1]] != target:
                raise ValueError(f"Проверь ранг для {qid} и {method}")
            top = []
            for mid in ids[ix[:10]].tolist():
                entry = labels[qid, mid]
                names[mid] = titles.get(str(mid), [f"Wikipedia ID {mid}", ""])
                top.append([mid, int(entry["grade"]), entry["source"], entry["reason"]])
            runs.append(dict(rank=rank, ndcg=float(row["nDCG@10"]), top=top))
        examples.append(dict(**q, runs=runs))
    return dict(scores=scores, names=names, examples=examples)


def build():
    titles = read_json(DATA / "index/titles.json")
    data = json.dumps(collect(titles), ensure_ascii=False, separators=(",", ":"))
    html = Path(__file__).with_name("show_results.html").read_text(encoding="utf-8")
    (ROOT / "index.html").write_text(
        html.replace("__DATA__", data.replace("<", "\\u003c")), encoding="utf-8"
    )


if __name__ == "__main__":
    build()
