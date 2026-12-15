import argparse
import collections
import csv
import math
import random
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features import clean, content, lexical, prepare_postings as load_postings
from src.bm25 import tokenize, term_weight, idf
from src.corpus import INDEX, CONFIG, DATA, TOT, load_split, read_json, write_json
from src.sampling import match_threads, PILOT_IDS
from src.neural_core import order_scores, fuse, SEED


def table(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def make_sets(mode, folder, ids):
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
    qids = (
        read_json(folder / "cp2/queries.json")
        if mode == "test"
        else sorted({r["qid"] for r in csv.DictReader((folder / "dev_known_item.csv").open())})
    )
    return {r["qid"]: (texts[r["qid"]], int(r["candidate_id"])) for r in split if r["qid"] in qids}


def prepare_postings(ids, queries):
    return load_postings(ids, queries, INDEX)


def eval_run(mode, folder, models, out, dense=True):
    out.mkdir(parents=True, exist_ok=True)
    lengths = read_json(INDEX / "lengths.json")
    ids = np.array(sorted(map(int, lengths)))
    lengths = np.array([lengths[str(i)] for i in ids])
    data = make_sets(mode, folder, ids)
    print(mode, len(data), flush=True)
    stop = set(read_json(CONFIG)["stopwords"].split())
    stem, postings = prepare_postings(ids, [v[0] for v in data.values()])
    names = read_json(INDEX / "titles.json")
    if mode != "proxy":
        old = np.load(folder / "full-rankings.npz")
        assert np.array_equal(old["film_ids"], ids)
        original = {m: old[m] for m in old["systems"]}
        orig_q = old["query_ids"].tolist()
    if dense:
        import torch

        torch.set_num_threads(3)
        from src.neural_models import Frozen

        enc = Frozen(models / "encoder", "cpu")
        mp = np.load(folder / "passage-map.npz")
        starts = mp["starts"]
        assert np.array_equal(mp["film_ids"], ids)
        vec = np.concatenate(
            [
                np.load(f)
                for f in sorted(
                    (
                        folder
                        / "cache"
                        / read_json(folder / "environment.json")["cache_key"]
                        / "passages"
                    ).glob("*.npy")
                )
            ]
        )
        qvec = np.load(folder / "query_vectors.npy")
        qo = read_json(folder / "query_order.json")
        encode = lambda t: enc.tok.encode(t, add_special_tokens=False, verbose=False)
    records = []
    audit = []
    details = []
    tops = {}
    stored = {"stem-rrf": [], "stem": []}
    for n, (q, (text, target)) in enumerate(data.items()):
        if n % 50 == 0:
            print(n, flush=True)
        t = int(np.searchsorted(ids, target))
        assert ids[t] == target
        raw = [w for w in tokenize(text) if w not in stop]
        words = content(text)
        stems = ["#" + stem(w) for w in words]
        scores = {
            "B1": lexical(raw, postings, lengths),
            "clean": lexical(words, postings, lengths),
            "stem": lexical(stems, postings, lengths),
            "stem-tf": lexical(stems, postings, lengths, repeat=True),
            "stem-tf-b035": lexical(stems, postings, lengths, 0.35, True),
            "stem-tf-b1": lexical(stems, postings, lengths, 1.0, True),
        }

        scores["stem-k03"] = lexical(stems, postings, lengths, k1=0.3)
        scores["stem-k03-tf"] = lexical(stems, postings, lengths, repeat=True, k1=0.3)
        scores["stem-k03-b1"] = lexical(stems, postings, lengths, b=1, k1=0.3)
        runs = {m: order_scores(s, ids) for m, s in scores.items()}
        if mode != "proxy":
            runs.update({m: a[orig_q.index(q)] for m, a in original.items() if m != "B1"})
            assert np.array_equal(runs["B1"], original["B1"][orig_q.index(q)]), q
        if dense:
            sentences = [s for s in re.split(r"(?<=[.?!])\s+", clean(text)) if len(content(s)) >= 3]
            parts = [encode(s) for s in [text, " ".join(words), *sentences]]
            V = enc.run([(p,) for p in parts])
            if mode != "proxy":
                assert V[0] @ qvec[qo.index(q)] > 0.9999
            sim = V @ vec.T
            per = np.maximum.reduceat(sim, starts, axis=1)
            if mode != "proxy":
                assert set(order_scores(per[0], ids)[:10]) == set(runs["D1-MaxP"][:10])
            else:
                runs["D1-MaxP"] = order_scores(per[0], ids)
            runs["dense-clean"] = order_scores(per[1], ids)
            runs["dense-sent"] = order_scores(per[2:].mean(0) if len(per) > 2 else per[1], ids)
            runs["clean-rrf"] = fuse([runs["stem-tf"], runs["dense-clean"]], ids)
            runs["clean-rrf-sent"] = fuse([runs["stem-tf"], runs["dense-sent"]], ids)
            runs["rrf-deep"] = fuse([runs["stem-tf"], runs["dense-clean"]], ids, depth=1000)

            def rescale(y):
                return (y - y.mean()) / max(y.std(), 1e-8)

            runs["zsum"] = order_scores(rescale(scores["stem-k03"]) + rescale(per[1]), ids)
            runs["stem-rrf"] = fuse([runs["stem"], runs["dense-clean"]], ids, depth=1000)
            runs["k03-rrf"] = fuse([runs["stem-k03"], runs["dense-clean"]], ids, depth=1000)
            runs["raw-rrf1000"] = fuse([runs["B1"], runs["D1-MaxP"]], ids, depth=1000)
            runs["clean-both100"] = fuse([runs["clean"], runs["dense-clean"]], ids)
            runs["stem-both100"] = fuse([runs["stem"], runs["dense-clean"]], ids)
            runs["clean-lex100"] = fuse([runs["clean"], runs["D1-MaxP"]], ids)
            if mode == "proxy":
                runs["Hybrid-RRF"] = fuse([runs["B1"], runs["D1-MaxP"]], ids)
        if mode != "proxy":
            for m, terms in [("B1", raw), ("stem-tf", stems)]:
                for role, j in [("target", t), ("winner", runs[m][0])]:
                    contributions = {}
                    for w, n in collections.Counter(terms).items():
                        if w not in postings:
                            continue
                        ii, tf = postings[w]
                        loc = np.flatnonzero(ii == j)
                        if len(loc):
                            contributions[w] = float(
                                term_weight(
                                    tf[loc[0]],
                                    lengths[j],
                                    lengths.mean(),
                                    idf(len(ids), len(ii)),
                                    1.5,
                                    0.75,
                                )
                            ) * (1 + math.log(n) if m == "stem-tf" else 1)
                    details.append(
                        dict(
                            qid=q,
                            method=m,
                            role=role,
                            id=ids[j],
                            title=names.get(str(ids[j]), ["?"])[0],
                            matched=len(contributions),
                            score=round(scores[m][j], 3),
                            terms=" ".join(
                                k
                                for k, v in sorted(contributions.items(), key=lambda p: -p[1])[:10]
                            ),
                        )
                    )
        if mode != "proxy" and dense:
            for name in stored:
                stored[name].append(runs[name])
        audit.append(
            dict(
                qid=q,
                target=target,
                title=names[str(target)][0],
                words=len(tokenize(text)),
                remaining=len(words),
                doc_length=lengths[t],
                tokens=len(parts[0]) if dense else "",
                clipped=max(0, len(parts[0]) - 254) if dense else "",
            )
        )
        tops[q] = {}
        for m, r in runs.items():
            rank = int(np.flatnonzero(r == t)[0]) + 1
            records.append(dict(qid=q, system=m, rank=rank))
            tops[q][m] = ids[r[:100]].tolist()
    summary = []
    for m in runs:
        values = np.array([r["rank"] for r in records if r["system"] == m])
        summary.append(
            dict(
                system=m,
                n=len(values),
                **{f"hit{k}": int((values <= k).sum()) for k in (1, 10, 20, 100, 1000)},
                mrr=np.round(np.mean(1 / values), 5),
                median=np.median(values),
            )
        )
    for row in summary:
        print(*row.values())
    if mode != "proxy" and dense:
        np.savez_compressed(
            out / "new-rankings.npz",
            film_ids=ids,
            query_ids=list(data),
            systems=["stem-rrf", "stem"],
            **{m: np.array(v, dtype=np.int32) for m, v in stored.items()},
        )
    for name, arr in [
        ("summary", summary),
        ("ranks", records),
        ("audit", audit),
        ("terms", details),
    ]:
        if arr:
            table(out / (name + ".csv"), arr)
    write_json(out / "top100.json", tops)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["dev", "test", "proxy"])
    p.add_argument("run", type=Path)
    p.add_argument("models", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--lexical-only", action="store_true")
    a = p.parse_args()
    eval_run(a.mode, a.run, a.models, a.out, not a.lexical_only)
