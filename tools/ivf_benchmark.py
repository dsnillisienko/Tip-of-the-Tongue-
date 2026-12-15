import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.neural_pipeline import save_table
from src.neural_core import SEED


def ordered(scores, indices, k):
    return indices[np.lexsort((indices, -scores))[:k]]


def run(path, nlist=256):
    from sklearn.cluster import MiniBatchKMeans
    from threadpoolctl import threadpool_limits

    info = json.loads((path / "environment.json").read_text())
    vec = np.concatenate(
        [
            np.load(p, allow_pickle=False)
            for p in sorted((path / "cache" / info["cache_key"] / "passages").glob("*.npy"))
        ]
    )
    with np.load(path / "passage-map.npz") as mp:
        starts, filmids = mp["starts"], mp["film_ids"]
    gids = np.repeat(filmids, np.diff(np.r_[starts, len(vec)]))
    query = np.load(path / "query_vectors.npy")
    qids = json.loads((path / "query_order.json").read_text())
    test = json.loads((path / "cp2/queries.json").read_text())
    import csv

    with (path / "cp2/qrels.tsv").open() as f:
        goals = {
            r["qid"]: int(r["movie_id"])
            for r in csv.DictReader(f, delimiter="\t")
            if r["grade"] == "2"
        }
    nlist = min(nlist, len(vec))
    all_ids = np.arange(len(vec), dtype=np.int32)
    records = []
    with threadpool_limits(limits=1):
        clock = time.perf_counter()
        rng = np.random.default_rng(SEED)
        subset = rng.choice(len(vec), min(25000, len(vec)), replace=False)
        km = MiniBatchKMeans(n_clusters=nlist, random_state=SEED, n_init=1, batch_size=1024)
        km.fit(vec[subset])
        labels = km.predict(vec)
        centers = km.cluster_centers_
        lists = [np.flatnonzero(labels == i).astype(np.int32) for i in range(nlist)]
        training = time.perf_counter() - clock
        for q in test:
            x = query[qids.index(q)]
            for probe in [0, *sorted({n for n in (1, 4, 16, 64, nlist) if n <= nlist})]:

                def search():
                    if probe:
                        clusters = np.argsort(((centers - x) ** 2).sum(1), kind="stable")[:probe]
                        idx = np.concatenate([lists[c] for c in clusters])
                        vals = vec[idx] @ x
                    else:
                        idx = all_ids
                        vals = vec @ x
                    top = ordered(vals, idx, 10)

                    film_rows = np.searchsorted(filmids, gids[idx])
                    scores = np.full(len(filmids), -np.inf, np.float32)
                    np.maximum.at(scores, film_rows, vals)
                    available = np.flatnonzero(np.isfinite(scores))
                    movies = filmids[ordered(scores[available], available, 10)]
                    return idx, top, movies

                search()
                times = []
                for _ in range(3):
                    t = time.perf_counter()
                    idx, top, movies = search()
                    times.append((time.perf_counter() - t) * 1000)
                if probe == 0:
                    truth = set(top)
                records.append(
                    dict(
                        qid=q,
                        method="exact" if probe == 0 else "IVF",
                        nprobe=probe,
                        latency_ms=float(np.median(times)),
                        window_recall10=len(truth.intersection(top)) / len(truth),
                        scanned_fraction=len(idx) / len(vec),
                        target_hit10=int(goals[q] in movies),
                        index_bytes=vec.nbytes
                        + (sum(l.nbytes for l in lists) + centers.nbytes if probe else 0),
                    )
                )
    save_table(path / "ivf_per_query.csv", records)
    table = []
    for p in dict.fromkeys(r["nprobe"] for r in records):
        group = [r for r in records if r["nprobe"] == p]
        lat = [r["latency_ms"] for r in group]
        table.append(
            dict(
                method=group[0]["method"],
                nlist=nlist,
                nprobe=p,
                p50_ms=np.percentile(lat, 50),
                p95_ms=np.percentile(lat, 95),
                build_seconds=training if p else 0,
                index_bytes=group[0]["index_bytes"],
                **{
                    k: np.mean([r[k] for r in group])
                    for k in ("window_recall10", "scanned_fraction", "target_hit10")
                }
            )
        )
    save_table(path / "ivf_summary.csv", table)
    return table


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("results", type=Path)
    p.add_argument("--nlist", type=int, default=256)
    a = p.parse_args()
    if a.nlist <= 0:
        p.error("--nlist must be positive")
    run(a.results, a.nlist)
