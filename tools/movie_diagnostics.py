import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.corpus import RESULTS, save_table
from src.metrics import paired


def read(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def summarize(folder, rows):
    cov = {r["id"]: r for r in read(folder / "coverage.csv")}
    if len(cov) != 42306 or len(rows) != 365 or len({r["target"] for r in rows}) != len(rows):
        raise ValueError("Проверь состав корпуса и вопросов")
    methods = list(rows[0])[5:]
    if len(methods) != 60:
        raise ValueError("Ожидалось 60 методов")
    for row in rows:
        for key in methods:
            row[key] = int(row[key])
            if not 1 <= row[key] <= len(cov):
                raise ValueError("Место за пределами корпуса")
    measures = []
    comparisons = []
    cases = []
    for split in ["dev", "proxy", "no-title", "updated", "unchanged", "short-plots"]:
        group = [r for r in rows if r["split"] == ("dev" if split == "dev" else "proxy")]
        if split == "no-title":
            group = [r for r in group if r["literal_title"] == "False"]
        if split in ["updated", "unchanged"]:
            group = [r for r in group if int(cov[r["target"]]["used"]) == int(split == "updated")]
        if split == "short-plots":
            group = [r for r in group if int(cov[r["target"]]["orig"]) < 150]
        for method in list(group[0])[5:]:
            ranks = np.array([r[method] for r in group])
            measures.append(
                dict(
                    split=split,
                    method=method,
                    n=len(group),
                    **{f"hit{k}": int((ranks <= k).sum()) for k in [1, 10, 20, 100, 1000]},
                    target_mrr=round(float((1 / ranks).mean()), 6),
                )
            )
            for control in [
                "B1",
                "base",
                "base-short-rrf",
                "triple-z",
                "combined-triple",
                "base-z",
            ]:
                for k in [10, 100]:
                    comparisons.append(dict(split=split, **paired(group, method, control, k)))
            if split in ["dev", "proxy"]:
                for r in group:
                    if (r["base"] <= 10) != (r[method] <= 10):
                        cases.append(
                            dict(
                                split=split,
                                method=method,
                                qid=r["qid"],
                                title=r["title"],
                                before=r["base"],
                                after=r[method],
                                updated=cov[r["target"]]["used"],
                            )
                        )
    save_table(folder / "all-summary.csv", measures)
    save_table(folder / "paired.csv", comparisons)
    save_table(folder / "changes.csv", cases)
    print("Verified", len(rows), "queries,", len(measures) // 6, "systems")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-ranks", type=Path, default=RESULTS / "movies-v5")
    folder = parser.parse_args().from_ranks
    summarize(folder, read(folder / "all-ranks.csv"))
