from pathlib import Path
import argparse
import time
import numpy as np
import torch
from diagnose_search import make_sets, content, INDEX, read_json
from src.corpus import plots, RESULTS
from src.neural_core import SEED

from src.splade import CONFIG, WEIGHTS, LIMIT, Sparse


def run(a):
    t = time.monotonic()
    model = Sparse(a.config, a.weights, a.device)
    ids = np.array(sorted(map(int, read_json(INDEX / "lengths.json"))))
    qs = {}
    for split in ["dev", "proxy"]:
        qs.update({k: " ".join(content(v[0])) for k, v in make_sets(split, a.run, ids).items()})
    queries = model.tokens(list(qs.values()), 254)
    q = np.concatenate([model.encode(queries[i : i + 8]) for i in range(0, len(qs), 8)])
    active = np.flatnonzero((q > 0).any(0))
    print(
        "active",
        len(active),
        "avg",
        np.mean((q > 0).sum(1)),
        time.monotonic() - t,
        flush=True,
    )
    assert len(active) > 100 and (q.max(1) > 0).all()
    head = model.model.cls.predictions
    columns = (
        head.decoder.weight[active.tolist()].detach(),
        head.bias[active.tolist()].detach(),
    )
    a.out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        a.out / "queries.npz",
        ids=ids,
        keys=list(qs),
        active=active,
        q=q[:, active],
        terms=model.tok.convert_ids_to_tokens(active.tolist()),
    )
    lookup = dict(plots())
    tokens = []
    for i in range(0, len(ids), 512):
        tokens.extend(model.tokens([lookup[m] for m in ids[i : i + 512]], LIMIT - 2))
    order = np.argsort(list(map(len, tokens)), kind="stable")
    check = [tokens[i] for i in order[-6:]]
    ref = model.encode(check)[:, active]
    reduced = model.encode(check, columns)
    print("check", np.max(abs(ref - reduced)), time.monotonic() - t, flush=True)
    assert np.allclose(ref, reduced, atol=0.025)

    order = order[::-1]
    start = time.monotonic()
    for j in range(0, len(ids), 1024):
        path = a.out / f"part-{j:05}.npz"
        idx = order[j : j + 1024]
        if path.exists():
            with np.load(path) as f:
                assert np.array_equal(idx, f["idx"]) and np.array_equal(f["active"], active)
            continue
        encoded = []
        for i in range(0, len(idx), a.batch):
            encoded.append(model.encode([tokens[k] for k in idx[i : i + a.batch]], columns))
        y = np.concatenate(encoded)
        r, c = np.nonzero(y)
        assert np.all(y.max(1) > 0)
        with path.with_suffix(".tmp").open("wb") as f:
            np.savez(
                f,
                idx=idx,
                r=r.astype("int16"),
                c=c.astype("int16"),
                values=y[r, c],
                active=active,
            )
        path.with_suffix(".tmp").replace(path)
        print(
            j + len(idx),
            round(time.monotonic() - start, 2),
            round(len(r) / len(idx)),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Exhaustive SPLADE via project-specific sparse postings. No labels in encoding."
    )
    p.add_argument("--run", type=Path, default=RESULTS / "kaggle-v3")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--config", type=Path, default=CONFIG)
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", type=int, default=32)
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    run(p.parse_args())
