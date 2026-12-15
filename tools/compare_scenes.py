import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.corpus import RESULTS
from src.neural_core import reorder
from src.neural_pipeline import save_table


def holm(p):
    p = np.asarray(p)
    adj = np.empty(len(p))
    running = 0.0
    for rank, i in enumerate(np.argsort(p)):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def load(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def compare(folder, out):
    rows = load(folder / "all-ranks.csv")
    summaries = []
    details = []
    for method in ["base", "triple-z", "combined-triple"]:
        with np.load(folder / f"{method}-ce.npz") as f:
            ids, pool, logits, windows = (
                f[k] for k in ("query_ids", "candidates", "full", "which")
            )
        if list(ids) != [r["qid"] for r in rows] or not np.isfinite(logits).all():
            raise ValueError("Некорректный кеш оценок")
        for n in (1, 2, 3):
            scores = logits[:, :, :n].max(axis=2)
            pairs = 20 + (np.diff(windows[:, :, :n], axis=2) != 0).sum(axis=(1, 2))
            ranks = []
            for row, films, s in zip(rows, pool, scores):
                target = int(row["target"])
                old = int(row[method])
                if (old <= 20 and films[old - 1] != target) or (old > 20 and target in films):
                    raise ValueError(row["qid"])
                order = reorder(films, s, 20, True)
                rank = order.tolist().index(target) + 1 if target in order else old
                if n in [1, 3]:
                    suffix = "full" if n == 1 else "max3"
                    assert rank == int(row[f"{method}-{suffix}-rrf"])
                ranks.append(rank)
                details.append(dict(method=method, scenes=n, qid=row["qid"], rank=rank))
            for split in ("dev", "proxy"):
                mask = np.array([r["split"] == split for r in rows])
                values = np.array(ranks)[mask]
                summaries.append(
                    dict(
                        split=split,
                        method=method,
                        scenes=n,
                        queries=len(values),
                        pairs=int(pairs[mask].sum()),
                        hit10=int((values <= 10).sum()),
                        target_mrr=float((1 / values).mean()),
                    )
                )
    comparisons = [
        r
        for r in load(folder / "paired.csv")
        if r["split"] == "proxy"
        and r["k"] == "10"
        and r["baseline"] == "base-short-rrf"
        and r["method"] != r["baseline"]
    ]
    for r, adj in zip(comparisons, holm([float(r["p_exact"]) for r in comparisons])):
        r["p_holm"] = adj
    out.mkdir(exist_ok=True, parents=True)
    save_table(out / "scenes.csv", summaries)
    save_table(out / "ranks.csv", details)
    save_table(out / "holm.csv", comparisons)


if __name__ == "__main__":
    compare(RESULTS / "movies-v5", RESULTS / "checks")
