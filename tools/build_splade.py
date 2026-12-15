import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.splade import CONFIG, LIMIT, WEIGHTS, Sparse
from src.corpus import DATA, INDEX, MOVIES, plots, read_json, sha256
from src.neural_core import SEED


def make_postings(rows, terms, weights, vocab_size):
    order = np.argsort(terms, kind="stable")
    offsets = np.r_[0, np.cumsum(np.bincount(terms, minlength=vocab_size))]
    return offsets, rows[order], weights[order]


def save(path, **arrays):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, **arrays)
    tmp.replace(path)


def build(folder, config, weights, device, batch):
    start = time.monotonic()
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    ids = np.array(sorted(map(int, read_json(INDEX / "lengths.json"))))
    model = Sparse(config, weights, device)
    vocab = model.model.config.vocab_size
    info = dict(
        corpus=sha256(MOVIES),
        weights=sha256(weights),
        vocab_size=vocab,
        tokenizer=sha256(config / "tokenizer.json"),
        limit=LIMIT,
        device=device,
        ids=hashlib.sha256(ids.tobytes()).hexdigest(),
    )
    key = hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()[:16]
    blocks = folder / key
    blocks.mkdir(exist_ok=True, parents=True)
    source = dict(plots())
    if sorted(source) != ids.tolist():
        raise ValueError("Не совпали ID в CMU и индексе")
    tokens = []
    for i in range(0, len(ids), 512):
        tokens.extend(model.tokens([source[m] for m in ids[i : i + 512]], LIMIT - 2))
    del source
    order = np.argsort(list(map(len, tokens)), kind="stable")[::-1]
    result = []
    print(len(ids), vocab, device, key, flush=True)
    for start_idx in range(0, len(ids), 1024):
        path = blocks / f"{start_idx:05}.npz"
        idx = order[start_idx : start_idx + 1024]
        if not path.exists():
            rows, terms, weights_block = [], [], []
            for j in range(0, len(idx), batch):
                group = idx[j : j + batch]
                x = model.encode([tokens[k] for k in group])
                if x.shape != (len(group), vocab) or (x.max(1) <= 0).any():
                    raise ValueError("Пустой вектор SPLADE")
                r, t = np.nonzero(x)
                rows.append(group[r].astype(np.int32))
                terms.append(t.astype(np.int32))
                weights_block.append(x[r, t])
            save(
                path,
                rows=np.concatenate(rows),
                terms=np.concatenate(terms),
                weights=np.concatenate(weights_block),
            )
        with np.load(path) as block:
            r, t, w = (block[name] for name in ("rows", "terms", "weights"))
            if not np.array_equal(np.unique(r), np.sort(idx)) or not np.isfinite(w).all():
                raise ValueError(path)
            result.append((r, t, w))
        print(start_idx + len(idx), round(time.monotonic() - start, 1), flush=True)
    rows, terms, values = (np.concatenate(v) for v in zip(*result))
    offsets, rows, values = make_postings(rows, terms, values, vocab)
    save(
        folder / "splade.npz",
        film_ids=ids,
        offsets=offsets,
        rows=rows,
        weights=values,
        metadata=json.dumps(info),
    )
    print(len(values), "ненулевых весов", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DATA / "sparse")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    build(args.out, args.config, args.weights, args.device, args.batch)
