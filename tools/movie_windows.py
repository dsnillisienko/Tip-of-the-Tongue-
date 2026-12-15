import time
import torch
import numpy as np
from movie_signals import inputs, settings, vectors, SEED, plots
from src.neural_models import Frozen
from src.neural_core import head_tail


def windows(qvec, matrix, starts, ends, rows):
    answer = []
    for i, group in enumerate(rows):
        for m in group:
            s = matrix[starts[m] : ends[m]] @ qvec[i]
            best = starts[m] + np.argsort(-s, kind="stable")[:3]
            answer.append(np.pad(best, (0, 3 - len(best)), mode="edge"))
    return np.array(answer).reshape(*rows.shape, 3)


def run(a):
    ids, queries = inputs(a)
    old = [np.load(a.v4 / x) for x in ["scores.npz", "proxy-scores.npz"]]
    assert np.array_equal(np.concatenate([s["query_ids"] for s in old]), list(queries))
    orig = np.vstack([s["candidates"][:, :20] for s in old])
    pool = orig if a.pool == "base" else np.load(a.out / (a.pool + "-pool.npy"))
    assert pool.shape == (len(queries), 20)
    idx = np.searchsorted(ids, pool)
    assert np.array_equal(ids[idx], pool)
    mp = np.load(a.run / "passage-map.npz")
    v = vectors(a)
    stored = np.load(a.cache / "qvec.npz")
    assert list(stored["keys"]) == list(queries) and np.array_equal(ids, stored["ids"])
    starts = mp["starts"]
    ends = np.r_[starts[1:], len(v)]
    which = windows(stored["q"], v, starts, ends, idx)
    if a.pool == "base":
        ref = np.concatenate([s["spans"][:, :20] for s in old])
        assert np.array_equal(mp["char_offsets"][which[:, :, 0]], ref)
    chosen = set(pool.ravel())
    lookup = {m: t for m, t in plots() if m in chosen}
    ce = Frozen(a.models / "reranker", a.device, True)
    encode = lambda seq: ce.tok(seq, add_special_tokens=False, verbose=False)["input_ids"]
    qs = encode(list(queries.values()))
    chunks = {}
    for m, scene in zip(pool.ravel(), which.reshape(-1, 3)):
        for j in scene:
            if j not in chunks:
                l, r = mp["char_offsets"][j]
                chunks[j] = lookup[m][l:r]
    docs = dict(zip(chunks, encode(list(chunks.values()))))
    result = {}
    known = {}
    if a.pool == "base":
        result["short"] = np.vstack((old[0]["orig-ce"][:, :20], old[1]["ce"]))
    else:
        prev = np.load(a.out / "base-ce.npz")
        for i, group in enumerate(orig):
            for j, m in enumerate(group):
                known[i, m] = (prev["short"][i, j], prev["full"][i, j])
    todo = []
    scores = np.full(which.shape, np.nan, np.float32)
    short = result.get("short", np.full(pool.shape, np.nan, np.float32))
    for i, group in enumerate(pool):
        for j, m in enumerate(group):
            if (i, m) in known:
                short[i, j], scores[i, j] = known[i, m]
                continue
            if a.pool != "base":
                todo.append((i, j, -1, head_tail(qs[i], 29), docs[which[i, j, 0]][:177]))
            for k, scene in enumerate(which[i, j]):
                if k and scene == which[i, j, k - 1]:
                    continue
                todo.append((i, j, k, qs[i], docs[scene]))
    todo.sort(key=lambda r: len(r[3]) + len(r[4]))
    print(
        len(todo),
        "new pairs, max tokens",
        max((len(r[3]) + len(r[4]) + 3 for r in todo), default=0),
        flush=True,
    )
    start = time.monotonic()
    for n in range(0, len(todo), 512):
        batch = todo[n : n + 512]
        logits = ce.run([(q, d) for _, _, _, q, d in batch])
        for (i, j, k, _, _), score in zip(batch, logits):
            if k < 0:
                short[i, j] = score
            else:
                scores[i, j, k] = score
        if n % 2048 == 0:
            print(n, round(time.monotonic() - start, 2), flush=True)
    for k in (1, 2):
        same = which[:, :, k] == which[:, :, k - 1]
        scores[:, :, k][same] = scores[:, :, k - 1][same]
    assert np.isfinite(scores).all() and np.isfinite(short).all()
    np.savez_compressed(
        a.out / (a.pool + "-ce.npz"),
        query_ids=list(queries),
        candidates=pool,
        which=which,
        short=short,
        full=scores,
    )
    print("Finished", time.monotonic() - start, flush=True)


if __name__ == "__main__":
    p = settings()
    p.add_argument("--pool", default="base")
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    run(p.parse_args())
