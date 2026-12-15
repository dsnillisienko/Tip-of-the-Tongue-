import numpy as np
import csv
import time
import torch
from movie_signals import inputs, settings, extras, SEED
from src.neural_models import Frozen, pack_plots
from src.neural_core import WINDOW, OVERLAP


def run(a):
    ids, texts = inputs(a)
    meta = list(csv.DictReader((a.out / "coverage.csv").open()))
    assert [int(r["id"]) for r in meta] == ids.tolist()
    changed = np.flatnonzero([r["used"] == "1" for r in meta])
    wiki, _ = extras(ids, a.cache / "wiki.zip")
    plots = [wiki[ids[m]][1] for m in changed]
    model = Frozen(a.models / "encoder", a.device)
    if a.device != "cpu":
        model.model.half()
    tokens, ranges, _, _, starts = pack_plots(model.tok, plots, WINDOW, OVERLAP)
    order = np.argsort(ranges[:, 1] - ranges[:, 0], kind="stable")
    print(len(plots), "movies", len(ranges), "windows", flush=True)
    begin = time.monotonic()
    folder = a.cache / "longer-vectors"
    folder.mkdir(exist_ok=True)
    v = np.empty((len(ranges), 384), np.float32)
    for j in range(0, len(order), 2048):
        idx = order[j : j + 2048]
        p = folder / f"{j}.npy"
        if not p.exists():
            block = model.run([(tokens[l:r],) for l, r in ranges[idx]])
            assert np.isfinite(block).all()
            with p.with_suffix(".tmp").open("wb") as f:
                np.save(f, block)
            p.with_suffix(".tmp").replace(p)
        v[idx] = np.load(p)
        print(j + len(idx), round(time.monotonic() - begin, 1), flush=True)
    ref = Frozen(a.models / "encoder", "cpu")
    take = order[:: max(1, len(order) // 32)]
    check = ref.run([(tokens[l:r],) for l, r in ranges[take]])
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    quality = np.einsum("ij,ij->i", v[take], check)
    assert quality.min() > 0.999
    print("CPU check", len(take), quality.min())
    queries = np.load(a.cache / "qvec.npz")
    assert list(queries["keys"]) == list(texts)
    result = np.load(a.cache / "dense.npy", mmap_mode="r")[0].copy()
    for j in range(0, len(texts), 32):
        sims = queries["q"][j : j + 32] @ v.T
        result[j : j + 32, changed] = np.maximum.reduceat(sims, starts, axis=1)
    np.save(a.cache / "alt.npy", result)


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    run(settings().parse_args())
