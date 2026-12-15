import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from movie_signals import table, settings
from audit_summary import paired


def read(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def run(a):
    combined = read(a.out / "cascade-ranks.csv")
    rows = []
    for split in ["dev", "proxy"]:
        z = np.load(a.out / f"retrieval-{split}-top.npz")
        ranks = read(a.out / f"retrieval-{split}-ranks.csv")
        assert list(z["keys"]) == [r["qid"] for r in ranks]
        for k in z.files:
            if k == "keys":
                continue
            top = z[k]
            assert all(len(set(v)) == 100 for v in top)
            for i, row in enumerate(ranks):
                target = int(row["target"])
                rank = int(row[k])
                assert top[i, rank - 1] == target if rank <= 100 else target not in top[i]
        for row in ranks:
            old = combined[len(rows)]
            assert row["qid"] == old["qid"] and row["target"] == old["target"]
            rows.append(
                {
                    **{k: row[k] for k in list(row)[:5]},
                    **{k: int(v) for k, v in {**row, **old}.items() if k not in list(row)[:5]},
                }
            )
    assert len(set(r["target"] for r in rows)) == len(rows) == 365
    assert len(combined) == len(rows)
    table(a.out / "all-ranks.csv", rows)
    summarize(a.out, rows)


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
    table(folder / "all-summary.csv", measures)
    table(folder / "paired.csv", comparisons)
    table(folder / "changes.csv", cases)
    print("Verified", len(rows), "queries,", len(measures) // 6, "systems")


if __name__ == "__main__":
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--from-ranks", type=Path)
    args, rest = p.parse_known_args()
    if args.from_ranks:
        if rest:
            p.error("Для --from-ranks нужен только каталог с all-ranks.csv и coverage.csv")
        summarize(args.from_ranks, read(args.from_ranks / "all-ranks.csv"))
    else:
        run(settings().parse_args())
