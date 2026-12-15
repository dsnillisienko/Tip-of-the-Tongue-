import csv
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.corpus import DATA, RESULTS, ROOT, TOT, load_split, read_json, save_table
from src.neural_core import SEED
from src.retrieval import MovieSearch
from src.sampling import PILOT_IDS, match_threads
from tools.movie_diagnostics import read


def make_sets(mode, rows, ids):
    split = load_split()
    if mode == "proxy":
        groups = match_threads(set(ids))
        exclude = (
            {int(x["candidate_id"]) for x in split}
            | PILOT_IDS
            | set(random.Random(SEED).sample(sorted(groups), 80))
        )
        lookup = {}
        with TOT.open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                if r["QuestionBody"].strip() and r["wikipediaURL"]:
                    lookup.setdefault(r["threadURL"], r["QuestionBody"])
        selected = [(groups[i][0][0], i) for i in sorted(set(groups) - exclude)]
        return {f"p{j:03d}": (lookup[t], i) for j, (t, i) in enumerate(selected)}
    texts = read_json(DATA / "queries/texts.json")
    qids = {r["qid"] for r in rows if r["split"] == mode}
    return {r["qid"]: (texts[r["qid"]], int(r["candidate_id"])) for r in split if r["qid"] in qids}


def check(engine, split):
    rows = read(RESULTS / "movies-v5/all-ranks.csv")
    queries = make_sets(split, rows, engine.ids)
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
    for field in ["cached", "live", "cached_ce", "live_ce"]:
        a = np.array([r[field] for r in ranks])
        print(split, field, (a <= 10).sum(), (a <= 100).sum(), (1 / a).mean(), flush=True)

    return ranks


if __name__ == "__main__":
    engine = MovieSearch(
        models=ROOT / "models" if (ROOT / "models").exists() else None,
        run=(
            RESULTS / "kaggle-v3" if (RESULTS / "kaggle-v3/cache").is_dir() else RESULTS / "rebuild"
        ),
    )
    rows = check(engine, "dev") + check(engine, "proxy")
    save_table(RESULTS / "checks/live.csv", rows)
