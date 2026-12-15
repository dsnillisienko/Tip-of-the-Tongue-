import numpy as np
from movie_signals import settings, inputs, table, lexical, read_json, INDEX
from diagnose_search import prepare_postings


def sparse_dot(q, rows, cols, values, n):
    perm = np.argsort(cols, kind="stable")
    ends = np.r_[0, np.cumsum(np.bincount(cols, minlength=q.shape[1]))]
    result = np.zeros((len(q), n), np.float32)
    for j in range(q.shape[1]):
        pos = perm[ends[j] : ends[j + 1]]
        if not len(pos):
            continue
        queries = np.flatnonzero(q[:, j])
        result[np.ix_(queries, rows[pos])] += np.outer(q[queries, j], values[pos])
    return result


def score(a, ids, texts):
    cache = a.cache / "sparse"
    data = np.load(cache / "queries.npz")
    assert list(data["keys"]) == list(texts) and np.array_equal(data["ids"], ids)
    q = data["q"]
    result = np.empty((len(q), len(ids)), np.float32)
    seen = np.zeros(len(ids), int)
    for path in sorted(cache.glob("part-*.npz")):
        with np.load(path) as batch:
            idx = batch["idx"]
            assert np.array_equal(batch["active"], data["active"])
            block = sparse_dot(q, batch["r"], batch["c"], batch["values"], len(idx))
            result[:, idx] = block
            np.add.at(seen, idx, 1)
    assert (seen == 1).all() and np.isfinite(result).all()
    np.save(a.cache / "splade.npy", result)


def expand(a, ids, texts):
    data = np.load(a.cache / "sparse/queries.npz")
    assert list(data["keys"]) == list(texts)
    q, terms = data["q"], data["terms"]
    sizes = read_json(INDEX / "lengths.json")
    lengths = np.array([sizes[str(i)] for i in ids])
    stem, post = prepare_postings(ids, [*texts.values(), " ".join(t for t in terms if t.isalpha())])
    expansion = []
    result = np.zeros((len(texts), len(ids)))
    for i, (key, text) in enumerate(texts.items()):
        original = list(dict.fromkeys("#" + stem(w) for w in text.split()))
        order = np.argsort(-q[i], kind="stable")
        picked = {}
        for j in order:
            if q[i, j] <= 0 or len(picked) >= 10:
                break
            word = terms[j]
            if not word.isalpha() or len(word) < 3:
                continue
            t = "#" + stem(word)
            if t in original or t in picked or t not in post:
                continue
            picked[t] = word
        result[i] = lexical(original, post, lengths) + 0.5 * lexical(list(picked), post, lengths)
        expansion.append(dict(qid=key, expansions=" ".join(picked.values())))
    table(a.out / "expansions.csv", expansion)
    np.save(a.cache / "expand.npy", result)


if __name__ == "__main__":
    p = settings()
    p.add_argument("--mode", choices=["expand", "dot", "both"], default="both")
    a = p.parse_args()
    ids, texts = inputs(a)
    if a.mode != "dot":
        expand(a, ids, texts)
    if a.mode != "expand":
        score(a, ids, texts)
