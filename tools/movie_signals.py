import argparse
import csv
import io
import json
import re
import tarfile
import zipfile
from collections import defaultdict, Counter
from functools import lru_cache
from pathlib import Path
import numpy as np
from diagnose_search import (
    make_sets,
    content,
    INDEX,
    read_json,
    tokenize,
    lexical,
    table,
)
from src.corpus import plots, RESULTS, MOVIES, sha256
from src.neural_core import SEED

WIKI_SHA = "4d2c2083cd8873c7b899b9aa3c133cab0fbe3427e178312e825f0b7ec4d05b4d"


def settings():
    p = argparse.ArgumentParser(
        description="Build movie and query features for the v5 experiments. No target features."
    )
    p.add_argument("--run", type=Path, default=RESULTS / "kaggle-v3")
    p.add_argument("--audit", type=Path, default=RESULTS / "retrieval-audit")
    p.add_argument("--v4", type=Path, default=RESULTS / "dev-v4")
    p.add_argument("--out", type=Path, default=RESULTS / "v5-repro")
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    return p


def inputs(a):
    ids = np.array(sorted(map(int, read_json(INDEX / "lengths.json"))))
    texts = {}
    for mode in ["dev", "proxy"]:
        texts.update({k: " ".join(content(t)) for k, (t, _) in make_sets(mode, a.run, ids).items()})
    a.out.mkdir(exist_ok=True, parents=True)
    return ids, texts


def key(t, y):
    return (" ".join(t.casefold().split()), y[:4])


def extras(ids, archive):
    assert sha256(archive) == WIKI_SHA
    cmu = defaultdict(list)
    extra = defaultdict(list)
    chosen = set(ids)
    with tarfile.open(MOVIES) as f:
        for line in f.extractfile("MovieSummaries/movie.metadata.tsv"):
            row = line.decode().rstrip("\n").split("\t")
            mid = int(row[0])
            if row[2] and row[3][:4].isdigit():
                cmu[key(row[2], row[3])].append(mid)
            if mid in chosen:
                for j in [6, 7, 8]:
                    extra[mid].extend(json.loads(row[j]).values())
        for line in f.extractfile("MovieSummaries/character.metadata.tsv"):
            row = line.decode().rstrip("\n").split("\t")
            mid = int(row[0])
            if mid in chosen:
                extra[mid].extend([row[3], row[8]])
    wiki = defaultdict(list)
    with zipfile.ZipFile(archive) as z, z.open("wiki_movie_plots_deduped.csv") as f:
        for r in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig")):
            k = key(r["Title"], r["Release Year"])
            if k in cmu:
                wiki[k].append((r["Wiki Page"], re.sub(r"\[\d+\]", "", r["Plot"])))
    match = {
        cmu[k][0]: v[0]
        for k, v in wiki.items()
        if len(cmu[k]) == len(v) == 1 and cmu[k][0] in chosen
    }
    fields = {i: " ".join(dict.fromkeys(x for x in vals if x)) for i, vals in extra.items()}
    return match, fields


def lexical_arrays(a, ids, texts):
    from nltk.stem.snowball import SnowballStemmer

    stem = lru_cache(None)(SnowballStemmer("english").stem)
    wiki, fields = extras(ids, a.cache / "wiki.zip")
    print("linked", len(wiki), flush=True)
    queries = [list(dict.fromkeys(stem(w) for w in t.split())) for t in texts.values()]
    terms = set(w for query in queries for w in query)
    source = dict(plots())
    kinds = ["stem", "longer", "meta", "combined"]
    postings = {k: defaultdict(list) for k in kinds}
    sizes = {k: [] for k in kinds}
    info = []
    for j, i in enumerate(ids):
        url, desc = wiki.get(i, ("", ""))
        orig = tokenize(source[i])
        alt = tokenize(desc)
        better = len(alt) > len(orig)
        meta = tokenize(fields.get(i, ""))

        def count(tokens):
            return Counter(w for w in map(stem, tokens) if w in terms)

        o = count(orig)
        b = count(alt) if better else o
        m = count(meta)
        length = max(len(orig), len(alt))
        info.append(
            dict(
                id=i,
                orig=len(orig),
                external=len(alt),
                used=int(better),
                extra=len(meta),
                url=url,
            )
        )
        for k, tf, n in zip(
            kinds,
            [o, b, o + m, b + m],
            [len(orig), length, len(orig) + len(meta), length + len(meta)],
        ):
            sizes[k].append(n)
            for w, c in tf.items():
                postings[k][w].append((j, c))
    table(a.out / "coverage.csv", info)
    del source, wiki, fields
    for k in kinds:
        post = {w: np.array(v, dtype=np.int32).T for w, v in postings.pop(k).items()}
        lengths = np.array(sizes[k])
        scores = np.stack([lexical(terms, post, lengths) for terms in queries])
        np.save(a.cache / (k + ".npy"), scores)
        print("scored", k, flush=True)


def vectors(a):
    folder = a.run / "cache" / read_json(a.run / "environment.json")["cache_key"] / "passages"
    matrix = np.concatenate([np.load(f) for f in sorted(folder.glob("*.npy"))])
    assert np.isfinite(matrix).all()
    return matrix


def dense_arrays(a, ids, texts):
    import torch
    from src.neural_models import Frozen

    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    m = Frozen(a.models / "encoder", "cpu")
    q = m.run([(m.tok.encode(t, add_special_tokens=False, verbose=False),) for t in texts.values()])
    v = vectors(a)
    mp = np.load(a.run / "passage-map.npz")
    assert np.array_equal(ids, mp["film_ids"]) and len(v) == len(mp["char_offsets"])
    np.savez(a.cache / "qvec.npz", q=q, keys=list(texts), ids=ids)
    start = mp["starts"]
    out = np.empty((2, len(q), len(ids)), dtype="float32")
    for j in range(0, len(q), 16):
        sims = q[j : j + 16] @ v.T
        for idx, x in enumerate(sims, j):
            best = np.maximum.reduceat(x, start)
            out[0, idx] = best

            winner = np.flatnonzero(x == np.repeat(best, np.diff(np.r_[start, len(x)])))
            x[winner[np.searchsorted(winner, start)]] = -np.inf
            runner = np.maximum.reduceat(x, start)
            out[1, idx] = (best + np.where(np.isfinite(runner), runner, best)) / 2
    assert np.isfinite(out).all()
    np.save(a.cache / "dense.npy", out)


if __name__ == "__main__":
    a = settings().parse_args()
    ids, texts = inputs(a)
    dense_arrays(a, ids, texts)
    lexical_arrays(a, ids, texts)
