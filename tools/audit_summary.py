import argparse
import csv
import math
import re
from pathlib import Path
from collections import defaultdict
from diagnose_search import make_sets, table, read_json, INDEX

import numpy as np


def read(p, delimiter=","):
    with p.open(encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def paired(rs, method, baseline, cut):
    wins = sum(v[method] <= cut < v[baseline] for v in rs)
    losses = sum(v[baseline] <= cut < v[method] for v in rs)
    discordant = wins + losses
    p = min(
        1.0,
        2 * sum(math.comb(discordant, i) for i in range(min(wins, losses) + 1)) / 2**discordant,
    )
    return dict(
        method=method,
        baseline=baseline,
        k=cut,
        n=len(rs),
        hits_new=sum(r[method] <= cut for r in rs),
        hits_old=sum(r[baseline] <= cut for r in rs),
        wins=wins,
        losses=losses,
        p_exact=p,
    )


def run(folder, out):
    ids = np.array(sorted(map(int, read_json(INDEX / "lengths.json"))))
    summary = []
    details = []
    seen = set()
    qrels = {(r["qid"], int(r["movie_id"])) for r in read(folder / "cp2/qrels.tsv", "\t")}
    before = read_json(folder / "top100.json")
    old_pairs = {
        (q, i)
        for q in read_json(folder / "cp2/queries.json")
        for run in before[q].values()
        for i in run[:10]
    }
    assert old_pairs - qrels == {
        (r["qid"], int(r["movie_id"])) for r in read(folder / "pool_extension.csv")
    }
    for mode in ("dev", "test", "proxy"):
        path = out / mode
        audit = {r["qid"]: r for r in read(path / "audit.csv")}
        data = make_sets(mode, folder, ids)
        goals = {t for _, t in data.values()}
        assert not goals & seen and len(goals) == len(data)
        seen.update(goals)
        ranks = defaultdict(dict)
        for r in read(path / "ranks.csv"):
            ranks[r["qid"]][r["system"]] = int(r["rank"])
        assert set(ranks) == set(audit) == set(data)
        for q, (query, t) in data.items():
            a = audit[q]
            assert int(a["target"]) == t
            a["literal_title"] = bool(re.search(r"\b" + re.escape(a["title"]) + r"\b", query, re.I))
            details.append(dict(split=mode, **a, **ranks[q]))
        if mode != "proxy":
            new = read_json(path / "top100.json")
            with np.load(path / "new-rankings.npz") as runs:
                assert np.array_equal(ids, runs["film_ids"])
                for method in runs["systems"]:
                    arr = runs[method]
                    assert np.all(np.sort(arr, axis=1) == np.arange(len(ids)))
                    for q, order in zip(runs["query_ids"], arr):
                        assert ids[order[:100]].tolist() == new[q][method]
                        assert ids[order[ranks[q][method] - 1]] == data[q][1]
            if mode == "test":
                delta = []
                for q, (text, t) in data.items():
                    for i in new[q]["stem-rrf"][:10]:
                        if (q, i) not in old_pairs | qrels:
                            delta.append(dict(qid=q, movie_id=i, grade=""))
                table(out / "additional_pairs.csv", delta)
        groups = {
            mode: list(ranks.values()),
            mode + "-short": [r for q, r in ranks.items() if int(audit[q]["doc_length"]) < 150],
            mode + "-long": [r for q, r in ranks.items() if int(audit[q]["doc_length"]) >= 150],
        }
        if mode == "proxy":
            groups["proxy-no-literal-title"] = [
                r for q, r in ranks.items() if not audit[q]["literal_title"]
            ]
        for tag, rs in groups.items():
            for m in ["stem", "stem-rrf"]:
                for b in ["B1", "Hybrid-RRF", "stem"]:
                    if m == b:
                        continue
                    for k in [10, 20, 100]:
                        summary.append(dict(split=tag, **paired(rs, m, b, k)))
    table(out / "paired.csv", summary)
    table(out / "per-query.csv", details)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.run, a.out)
