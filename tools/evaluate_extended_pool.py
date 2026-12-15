import argparse
import csv
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.metrics import evaluate, aggregate
from src.neural_pipeline import save_table


def evaluate_pool(folder, filled):
    grades = {}
    with (folder / "cp2/qrels.tsv").open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            grades.setdefault(r["qid"], {})[int(r["movie_id"])] = int(r["grade"])
    with (folder / "pool_extension.csv").open() as f:
        expected = {(r["qid"], int(r["movie_id"])) for r in csv.DictReader(f)}
    seen = set()
    with filled.open() as f:
        for r in csv.DictReader(f):
            k = r["qid"], int(r["movie_id"])
            if k not in expected or k in seen or r["grade"].strip() not in ("0", "1"):
                raise ValueError(f"Неизвестная пара, дубликат или неполная оценка 0/1: {k}")
            seen.add(k)
            grades[k[0]][k[1]] = int(r["grade"])
    if seen != expected:
        raise ValueError(f"Осталось разметить {len(expected-seen)} пар")
    detail = []
    summaries = []
    with np.load(folder / "full-rankings.npz") as data:
        idx = {q: i for i, q in enumerate(data["query_ids"])}
        ids = data["film_ids"]
        for m in data["systems"]:
            runs = data[m]
            res = [
                dict(qid=q, system=m, **evaluate(ids[runs[idx[q]]].tolist(), g))
                for q, g in grades.items()
            ]
            detail.extend(res)
            summaries.append(
                dict(
                    system=m,
                    **aggregate(
                        [{k: v for k, v in r.items() if k not in ("qid", "system")} for r in res]
                    ),
                )
            )
    save_table(folder / "metrics_expanded_pool.csv", summaries)
    save_table(folder / "per_query_expanded_pool.csv", detail)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("results", type=Path)
    p.add_argument("filled_csv", type=Path)
    a = p.parse_args()
    evaluate_pool(a.results, a.filled_csv)
