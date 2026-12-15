import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare_scenes import load
from diagnose_search import make_sets
from src.corpus import ROOT, RESULTS
from src.neural_pipeline import save_table
from src.retrieval import MovieSearch


def check(engine, split):
    rows = load(RESULTS / "movies-v5/all-ranks.csv")
    queries = make_sets(split, RESULTS / "kaggle-v3", engine.ids)
    ranks = []
    for r in rows:
        if r["split"] != split:
            continue
        qid = r["qid"]
        text, target = queries[qid]
        if int(r["target"]) != target:
            raise ValueError(qid)
        order, sims, query, _ = engine.retrieve(text)
        pos = np.flatnonzero(engine.ids[order] == target).item()
        live = pos + 1
        live_ce = live
        if live <= 20:
            new, _ = engine.rerank(order, sims, query, 3)
            live_ce = np.flatnonzero(engine.ids[new] == target).item() + 1
        ranks.append(
            dict(
                qid=qid,
                cached=int(r["triple-z"]),
                live=live,
                cached_ce=int(r["triple-z-max3-rrf"]),
                live_ce=live_ce,
            )
        )
        if len(ranks) % 25 == 0:
            print(split, len(ranks), flush=True)
    if len(ranks) != len(queries):
        raise ValueError(split)
    out = RESULTS / "checks"
    out.mkdir(exist_ok=True)
    save_table(out / f"live-{split}.csv", ranks)
    for field in ["cached", "live", "cached_ce", "live_ce"]:
        a = np.array([r[field] for r in ranks])
        print(split, field, (a <= 10).sum(), (a <= 100).sum(), (1 / a).mean(), flush=True)


if __name__ == "__main__":
    engine = MovieSearch(
        models=ROOT / "models" if (ROOT / "models").exists() else None,
        run=(
            RESULTS / "kaggle-v3" if (RESULTS / "kaggle-v3/cache").is_dir() else RESULTS / "rebuild"
        ),
    )
    for split in ("dev", "proxy"):
        check(engine, split)
