import argparse
import csv
import time
from pathlib import Path
import numpy as np
import torch
from dev_cascade import (
    RESULTS,
    COLBERT,
    Frozen,
    Late,
    content,
    read_json,
    make_sets,
    plots,
    head_tail,
    maxsim,
    reorder,
    table,
)
from audit_summary import paired


def prepare(a, ids, queries):
    tops = read_json(a.audit / "proxy/top100.json")
    pool = np.array([tops[q]["stem-rrf"][:20] for q in queries])
    offsets = np.searchsorted(ids, pool)
    assert np.array_equal(ids[offsets], pool)
    assert all(len(set(x)) == 20 for x in pool)
    mp = np.load(a.run / "passage-map.npz")
    starts = mp["starts"]
    ends = np.r_[starts[1:], len(mp["char_offsets"])]
    meta = read_json(a.run / "environment.json")
    vec = np.concatenate(
        [
            np.load(f)
            for f in sorted((a.run / "cache" / meta["cache_key"] / "passages").glob("*.npy"))
        ]
    )
    assert len(vec) == ends[-1]
    encoder = Frozen(a.models / "encoder", "cpu")
    qvec = encoder.run(
        [
            (encoder.tok.encode(t, add_special_tokens=False, verbose=False),)
            for t in queries.values()
        ]
    )
    assert np.isfinite(qvec).all()
    windows = np.array(
        [
            [starts[m] + np.argmax(vec[starts[m] : ends[m]] @ v) for m in group]
            for group, v in zip(offsets, qvec)
        ]
    )
    spans = mp["char_offsets"][windows]
    chosen = set(pool.ravel())
    lookup = {m: p for m, p in plots() if m in chosen}
    docs = [lookup[m][l:r] for m, (l, r) in zip(pool.ravel(), spans.reshape(-1, 2))]
    return pool, spans, docs


@torch.inference_mode()
def run(a, ids, queries):
    start = time.monotonic()
    pool, spans, texts = prepare(a, ids, queries)
    ce = Frozen(a.models / "reranker", a.device, classifier=True)
    late = Late(a.colbert, a.device)
    assert ce.tok.get_vocab() == late.tok.get_vocab()
    tokenize = lambda seq: late.tok(seq, add_special_tokens=False, verbose=False)["input_ids"]
    docs = [d[:177] for d in tokenize(texts)]
    query = [head_tail(q, 29) for q in tokenize(list(queries.values()))]
    features = torch.cat(
        [late.encode(query[i : i + 16], True)[0] for i in range(0, len(query), 16)]
    )
    ce_scores = []
    col_scores = []
    for i in range(0, len(docs), 16):
        batch = docs[i : i + 16]
        rows = [n // 20 for n in range(i, i + len(batch))]
        d, valid = late.encode(batch, False)
        col_scores.extend(maxsim(features[rows], d, valid).cpu().numpy())
        ce_scores.extend(ce.run([(query[r], b) for r, b in zip(rows, batch)]))
        if i % 800 == 0:
            print(i, round(time.monotonic() - start, 2), flush=True)
    assert np.isfinite(ce_scores).all() and np.isfinite(col_scores).all()
    np.savez_compressed(
        a.out / "proxy-scores.npz",
        query_ids=list(queries),
        candidates=pool,
        spans=spans,
        ce=np.array(ce_scores).reshape(pool.shape),
        colbert=np.array(col_scores).reshape(pool.shape),
    )
    print("Done", round(time.monotonic() - start, 2))


def summarize(a, data):
    info = {
        r["qid"]: r
        for r in csv.DictReader((a.audit / "per-query.csv").open())
        if r["split"] == "proxy"
    }
    scores = np.load(a.out / "proxy-scores.npz")
    assert list(data) == list(scores["query_ids"]) == list(info)
    rows = []
    for i, (q, (_, target)) in enumerate(data.items()):
        base = scores["candidates"][i]
        old = int(info[q]["stem-rrf"])
        assert int(info[q]["target"]) == target
        assert base[old - 1] == target if old <= 20 else target not in base
        row = dict(
            qid=q,
            target=target,
            title=info[q]["title"],
            literal=info[q]["literal_title"],
            orig=old,
        )
        for name in ["ce", "colbert"]:
            for prior in [False, True]:
                order = reorder(base, scores[name][i], 20, prior)
                row[name + ("+prior" if prior else "")] = (
                    order.tolist().index(target) + 1 if target in order else old
                )
        rows.append(row)
    table(a.out / "proxy-per-query.csv", rows)
    summary = []
    for subset, group in [
        ("all", rows),
        ("no-title", [r for r in rows if r["literal"] == "False"]),
    ]:
        for m in ["orig", "ce", "ce+prior", "colbert", "colbert+prior"]:
            ranks = np.array([r[m] for r in group])
            summary.append(
                dict(
                    subset=subset,
                    **paired(group, m, "orig", 10),
                    hits1=int(sum(ranks == 1)),
                    hits20=int(sum(ranks <= 20)),
                    target_mrr=round(float(np.mean(1 / ranks)), 6)
                )
            )
    table(a.out / "proxy-summary.csv", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Frozen top-20 transfer check on automatically linked movies. No Test queries."
    )
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--colbert", type=Path, default=COLBERT)
    p.add_argument("--out", type=Path, default=RESULTS / "dev-reproduction")
    p.add_argument("--run", type=Path, default=RESULTS / "kaggle-v3")
    p.add_argument("--audit", type=Path, default=RESULTS / "retrieval-audit")
    p.add_argument("--device", default="cpu")
    p.add_argument("--report-only", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(20260605)
    torch.set_num_threads(4)
    ids = np.load(a.run / "passage-map.npz")["film_ids"]
    data = make_sets("proxy", a.run, ids)
    if not a.report_only:
        run(a, ids, {k: " ".join(content(t)) for k, (t, _) in data.items()})
    summarize(a, data)
