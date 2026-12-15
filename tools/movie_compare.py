import csv
import numpy as np
from movie_signals import settings, inputs, table, read_json
from audit_summary import paired
from src.neural_core import order_scores, reorder, zscore


def rr(ids, *orders):
    votes = np.zeros(len(ids))
    points = 1 / (60 + np.arange(1, min(1000, len(ids)) + 1))
    for order in orders:
        votes[order[:1000]] += points
    prefix = np.flatnonzero(votes)
    best = prefix[order_scores(votes[prefix], ids[prefix])]
    return np.r_[best, orders[0][votes[orders[0]] == 0]]


def candidates(ids, x):
    rank = lambda s: order_scores(s, ids)
    combine = lambda *names: rr(ids, *(runs[key] for key in names))
    runs = {k: rank(v) for k, v in x.items()}
    runs["base"] = combine("stem", "dense")
    runs["top2-rrf"] = combine("stem", "top2")
    runs["base-z"] = rank(zscore(x["stem"]) + zscore(x["dense"]))
    for key in ["longer", "meta", "combined", "expand", "local"]:
        runs[key + "-rrf"] = combine(key, "dense")
    for key in ["longer", "combined", "local"]:
        runs[key + "-both"] = combine("stem", key)
        runs[key + "-tri"] = combine("stem", key, "dense")
    if "alt" in x:
        runs["union"] = rank(np.maximum(x["alt"], x["dense"]))
        runs["alt-rrf"] = combine("longer", "alt")
        runs["union-rrf"] = combine("longer-both", "union")
        runs["alt-dual"] = combine("base", "alt-rrf")
    if "splade" in x:
        runs["stem-sparse"] = combine("stem", "splade")
        runs["dense-sparse"] = combine("dense", "splade")
        runs["triple"] = combine("stem", "dense", "splade")
        runs["triple-z"] = rank(sum(zscore(x[k]) for k in ["stem", "dense", "splade"]))
        runs["longer-sparse"] = combine("longer", "splade")
        runs["longer-triple"] = combine("longer", "dense", "splade")
        runs["combined-triple"] = combine("combined", "dense", "splade")
    return runs


def loads(a, early):
    keys = ["stem", "longer", "meta", "combined", "expand", "local"]
    if not early:
        keys += ["splade", "alt"]
    arrays = {k: np.load(a.cache / (k + ".npy"), mmap_mode="r") for k in keys}
    arrays["dense"], arrays["top2"] = np.load(a.cache / "dense.npy", mmap_mode="r")
    return arrays


def new_ranks(a):
    ids, texts = inputs(a)
    ref = {
        r["qid"]: r
        for r in csv.DictReader((a.audit / "per-query.csv").open())
        if r["split"] in ("dev", "proxy")
    }
    index = loads(a, a.early)
    top = {}
    old = {}
    for mode in ["dev", "proxy"]:
        if a.split != "all" and a.split != mode:
            continue
        old.update(read_json(a.audit / mode / "top100.json"))
    rows = []
    for i, qid in enumerate(texts):
        if qid not in old:
            continue
        r = ref[qid]
        x = {k: v[i] for k, v in index.items()}
        runs = candidates(ids, x)
        for k, oldkey in [
            ("stem", "stem"),
            ("dense", "dense-clean"),
            ("base", "stem-rrf"),
        ]:
            assert ids[runs[k][:100]].tolist() == old[qid][oldkey], (qid, k)
        t = np.searchsorted(ids, int(r["target"]))
        assert ids[t] == int(r["target"])
        row = {k: r[k] for k in ["split", "qid", "target", "title", "literal_title"]}
        row["B1"] = int(r["B1"])
        for name, order in runs.items():
            row[name] = int(np.flatnonzero(order == t)[0] + 1)
            top.setdefault(name, []).append(ids[order[:100]])
        assert row["base"] == int(r["stem-rrf"])
        rows.append(row)
        if len(rows) % 50 == 0:
            print("Measured", len(rows), flush=True)
    prefix = ("early" if a.early else "retrieval") + "-" + a.split
    table(a.out / (prefix + "-ranks.csv"), rows)
    np.savez_compressed(a.out / (prefix + "-top.npz"), keys=[r["qid"] for r in rows], **top)
    summarize(a, rows, prefix)


def summarize(a, rows, prefix, baseline="base"):
    groups = {
        "dev": [r for r in rows if r["split"] == "dev"],
        "proxy": [r for r in rows if r["split"] == "proxy"],
        "no-title": [r for r in rows if r["split"] == "proxy" and r["literal_title"] == "False"],
    }
    info = []
    for group, data in groups.items():
        if not data:
            continue
        for name in list(data[0])[5:]:
            ranks = np.array([r[name] for r in data])
            changes = paired(data, name, baseline, 10)
            info.append(
                dict(
                    split=group,
                    system=name,
                    n=len(data),
                    **{"hit" + str(k): int(sum(ranks <= k)) for k in (1, 10, 20, 100, 1000)},
                    mrr=round(float(np.mean(1 / ranks)), 6),
                    wins=changes["wins"],
                    losses=changes["losses"],
                    p=changes["p_exact"]
                )
            )
    table(a.out / (prefix + "-summary.csv"), info)


def cascade(a):
    files = [a.out / ("retrieval-" + s + "-ranks.csv") for s in ["dev", "proxy"]]
    top = [np.load(a.out / ("retrieval-" + s + "-top.npz")) for s in ["dev", "proxy"]]
    rows = [r for f in files for r in csv.DictReader(f.open())]
    ids, texts = inputs(a)
    assert list(texts) == [r["qid"] for r in rows]
    sparse = np.load(a.cache / "splade.npy", mmap_mode="r")
    previous = [
        *csv.DictReader((a.v4 / "per-query.csv").open()),
        *csv.DictReader((a.v4 / "proxy-per-query.csv").open()),
    ]
    result = [{**{k: r[k] for k in list(r)[:5]}, "B1": int(r["B1"])} for r in rows]
    for method in dict.fromkeys(["base", *a.pick.split(",")]):
        pool = np.vstack([z[method][:, :20] for z in top])
        assert np.array_equal(np.concatenate([z["keys"] for z in top]), list(texts))
        if a.export:
            np.save(a.out / (method + "-pool.npy"), pool)
            continue
        data = np.load(a.out / (method + "-ce.npz"))
        assert np.array_equal(data["candidates"], pool) and list(data["query_ids"]) == list(texts)
        full = data["full"]
        variants = {
            "short": data["short"],
            "full": full[:, :, 0],
            "max3": full.max(2),
            "sparse": np.take_along_axis(sparse, np.searchsorted(ids, pool), axis=1),
        }
        for i, (record, old, group) in enumerate(zip(result, rows, pool)):
            t = int(record["target"])
            rank = record[method] = int(old[method])
            assert len(set(group)) == 20 and (
                (rank <= 20 and group[rank - 1] == t) or (rank > 20 and t not in group)
            )
            for tag, v in variants.items():
                for prior in (False, True):
                    order = reorder(group, v[i], 20, prior)
                    newrank = order.tolist().index(t) + 1 if t in order else rank
                    record[method + "-" + tag + ("-rrf" if prior else "-only")] = newrank
            if method == "base":
                key = "orig-ce + prior@20" if record["split"] == "dev" else "ce+prior"
                assert previous[i]["qid"] == old["qid"] and record["base-short-rrf"] == int(
                    previous[i][key]
                )
    if not a.export:
        table(a.out / "cascade-ranks.csv", result)
        summarize(a, result, "cascade", "base-short-rrf")


if __name__ == "__main__":
    p = settings()
    p.add_argument("--early", action="store_true")
    p.add_argument("--split", choices=["dev", "proxy", "all"], default="dev")
    p.add_argument("--pick")
    p.add_argument("--export", action="store_true")
    a = p.parse_args()
    if a.pick:
        cascade(a)
    else:
        new_ranks(a)
