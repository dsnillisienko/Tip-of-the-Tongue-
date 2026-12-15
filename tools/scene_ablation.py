import argparse
import numpy as np
import torch
from pathlib import Path
from diagnose_search import (
    read_json,
    INDEX,
    table,
    content,
    prepare_postings,
    lexical,
    order_scores,
    fuse,
    make_sets,
)


from src.corpus import RESULTS
from src.neural_models import Frozen


def measure(a):
    sizes = read_json(INDEX / "lengths.json")
    ids = np.array(sorted(map(int, sizes)))
    lengths = np.array([sizes[str(i)] for i in ids])
    split = make_sets("dev", a.run, ids)
    saved = read_json(a.out / "selection.json")
    cases = []
    for key, (text, target) in split.items():
        s = saved[key]
        if " ".join(content(text)) == s["query"]:
            continue
        for i, p in enumerate(s["sentences"], 1):
            if i in s["indices"]:
                continue
            restored = " ".join(
                part for j, part in enumerate(s["sentences"], 1) if j == i or j in s["indices"]
            )
            cases.append((key, i, " ".join(content(restored))))
    stem, postings = prepare_postings(ids, [t for _, _, t in cases])
    mp = np.load(a.run / "passage-map.npz")
    assert np.array_equal(mp["film_ids"], ids)
    folder = a.run / "cache" / read_json(a.run / "environment.json")["cache_key"] / "passages"
    vec = np.concatenate([np.load(f) for f in sorted(folder.glob("*.npy"))])
    enc = Frozen(a.models / "encoder", "cpu")
    V = enc.run(
        [(enc.tok.encode(t, add_special_tokens=False, verbose=False),) for _, _, t in cases]
    )
    assert np.isfinite(V).all()
    ref = np.load(a.out / "retrieval.npz")
    assert np.array_equal(ids, ref["film_ids"])
    orig = ref["orig"]
    short = ref["qwen"]
    rows = []
    for (key, i, t), s in zip(cases, V @ vec.T):
        bow = order_scores(lexical(["#" + stem(w) for w in t.split()], postings, lengths), ids)
        dense = order_scores(np.maximum.reduceat(s, mp["starts"]), ids)
        run = fuse([bow, dense], ids, depth=1000)
        idx = ref["query_ids"].tolist().index(key)

        def rank(order):
            return int(np.flatnonzero(ids[order] == split[key][1])[0] + 1)

        rows.append(
            dict(
                qid=key,
                restored_sentence=i,
                original=rank(orig[idx]),
                shortened=rank(short[idx]),
                restored=rank(run),
            )
        )
    table(a.out / "restore.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Post-hoc diagnostic. Restore each omitted sentence, one at a time. No tuning."
    )
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--run", type=Path, default=RESULTS / "kaggle-v3")
    p.add_argument("--out", type=Path, default=RESULTS / "dev-reproduction")
    torch.manual_seed(20260605)
    torch.set_num_threads(4)
    measure(p.parse_args())
