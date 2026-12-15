import argparse
from pathlib import Path
import numpy as np
import torch
from diagnose_search import make_sets, read_json, table, content, DATA
from src.neural_pipeline import read_films
from src.neural_models import Frozen


def run(folder, models, out, mode="dev"):
    torch.set_num_threads(4)
    ids, plots, _ = read_films(DATA / "raw/MovieSummaries.tar.gz")
    test = make_sets(mode, folder, ids)
    old = read_json(folder / "top100.json")
    pairs = {(p["qid"], p["film_id"]): p for p in read_json(folder / "ce_pairs.json")}
    spans = np.load(folder / "passage-map.npz")["char_offsets"]
    ce = Frozen(models / "reranker", "cpu", True)
    tok = lambda s: ce.tok.encode(s, add_special_tokens=False, verbose=False)
    records = []
    for q, (text, target) in test.items():
        cand = old[q]["Hybrid-RRF"][:20]
        if target not in cand:
            continue
        spans_q = []
        for i in cand:
            l, r = spans[pairs[q, i]["chunk"]]
            spans_q.append(tok(plots[np.searchsorted(ids, i)][l:r]))
        original = np.array([pairs[q, i]["logit"] for i in cand])
        query = tok(" ".join(content(text)))
        cleaned = ce.run([(query, s) for s in spans_q])
        order = np.arange(len(cand))
        arrangements = {
            "Hybrid-RRF": order,
            "CE@20": np.argsort(-original, kind="stable"),
            "CE-clean": np.argsort(-cleaned, kind="stable"),
        }
        for name in ("CE@20", "CE-clean"):
            reciprocal = 1 / (60 + order + 1) + 1 / (60 + np.argsort(arrangements[name]) + 1)
            arrangements[name + "+prior"] = np.argsort(-reciprocal, kind="stable")
        assert [cand[i] for i in arrangements["CE@20"]] == old[q]["CE@20"][:20]
        records.append(
            dict(
                qid=q, **{m: 1 + list(v).index(cand.index(target)) for m, v in arrangements.items()}
            )
        )
    print(records)
    table(out / "reranking.csv", records)
    print(
        "Total",
        len(test),
        "eligible",
        len(records),
        "hits",
        {m: sum(r[m] <= 10 for r in records) for m in arrangements},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["dev", "test"])
    p.add_argument("run", type=Path)
    p.add_argument("models", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.run, a.models, a.out, a.mode)
