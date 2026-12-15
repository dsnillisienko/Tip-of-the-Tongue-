from pathlib import Path
import argparse
import numpy as np
from diagnose_search import (
    INDEX,
    read_json,
    content,
    prepare_postings,
    lexical,
    fuse,
    order_scores,
)
from src.neural_core import passages_to_films
from src.neural_models import Frozen
from src.corpus import plots, RESULTS
import torch


def search(text, folder, models, k=10):
    words = content(text)
    if not words or not any(w.isalpha() for w in words):
        raise ValueError("Enter a description in English.")
    meta = read_json(folder / "environment.json")
    sizes = read_json(INDEX / "lengths.json")
    ids = np.array(sorted(map(int, sizes)))
    lengths = np.array([sizes[str(i)] for i in ids])
    with np.load(folder / "passage-map.npz") as mp:
        if not np.array_equal(ids, mp["film_ids"]):
            raise ValueError("Corpus ID mismatch")
        starts = mp["starts"]
        spans = mp["char_offsets"]
    stem, postings = prepare_postings(ids, [text])
    s = lexical(["#" + stem(w) for w in words], postings, lengths)
    bow = order_scores(s, ids)
    files = sorted((folder / "cache" / meta["cache_key"] / "passages").glob("*.npy"))
    enc = Frozen(models / "encoder", "cpu")
    q = enc.run([(enc.tok.encode(" ".join(words), add_special_tokens=False, verbose=False),)])[0]
    sims = np.concatenate([np.load(f, allow_pickle=False) @ q for f in files])
    if len(sims) != len(spans):
        raise ValueError("Incomplete embedding cache")
    scores, best = passages_to_films(sims, starts)
    dense = order_scores(scores, ids)
    hybrid = fuse([bow, dense], ids, depth=1000) if s.max() > 0 else dense
    ranks_b = np.argsort(bow) + 1
    ranks_d = np.argsort(dense) + 1
    titles = read_json(INDEX / "titles.json")
    chosen = set(ids[hybrid[:k]])
    synopsis = {i: p for i, p in plots() if i in chosen}
    for i in hybrid[:k]:
        m = int(ids[i])
        l, r = spans[best[i]]
        title, year = titles.get(str(m), [str(m), ""])
        yield m, title, year, int(ranks_b[i]) if s[i] > 0 else None, int(ranks_d[i]), synopsis[m][
            l:r
        ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Exploratory stem-rrf search. Requires a v3 passage cache and the same MiniLM."
    )
    p.add_argument("query")
    p.add_argument("--run", type=Path, default=RESULTS / "kaggle-v3")
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--evidence", action="store_true")
    args = p.parse_args()
    if args.k < 1:
        p.error("k must be positive")
    torch.set_num_threads(3)
    for n, (m, title, year, b, d, s) in enumerate(
        search(args.query, args.run, args.models, args.k), 1
    ):
        print(f"{n}. {title} ({year}) · {m} · BM25 {b} · MaxP {d}")
        if args.evidence:
            print(s, "\n")
