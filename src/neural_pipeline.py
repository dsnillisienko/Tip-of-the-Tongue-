import csv
import hashlib
import json
import os
import platform
import shutil
import tarfile
import time
import zipfile
from pathlib import Path

import numpy as np

from .metrics import aggregate, evaluate
from .neural_core import (
    OVERLAP,
    SEED,
    WIDTH,
    WINDOW,
    fuse,
    order_scores,
    passages_to_films,
    rerank_prefix,
    rewrite_query,
    select_primary,
)


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def dump(p, x):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(x, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(t, p)


def hashfile(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def unpack(bundle, dst, expected):
    if hashfile(bundle) != expected:
        raise ValueError("Неверная версия tot-assets-v1.totbundle")
    dst.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle) as z:
        spec = json.loads(z.read("manifest.json"))
        for name, h in spec.items():
            p = (dst / name).resolve()
            if not p.is_relative_to(dst.resolve()):
                raise ValueError(name)
            if p.exists() and hashfile(p) == h:
                continue
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".unpack")
            with z.open(name) as inp, tmp.open("wb") as out:
                shutil.copyfileobj(inp, out)
            if hashfile(tmp) != h:
                raise ValueError(name)
            os.replace(tmp, p)
        dump(dst / "manifest.json", spec)
    return dst


def read_films(archive):
    plots = {}
    names = {}
    with tarfile.open(archive) as a:
        for l in a.extractfile("MovieSummaries/plot_summaries.txt"):
            i, s = l.decode().rstrip("\r\n").split("\t", 1)
            plots[int(i)] = s
        for l in a.extractfile("MovieSummaries/movie.metadata.tsv"):
            i, _, name, year, *_ = l.decode().split("\t")
            names[int(i)] = (name, year[:4])
    ids = np.array(sorted(plots), dtype=np.int64)
    return ids, [plots[i] for i in ids], [names.get(i, (str(i), "")) for i in ids]


def cp2(assets, state, out, count=None):
    from .judgments import select_test

    rows = [json.loads(s) for s in (assets / "data/queries/split.jsonl").read_text().splitlines()]
    if state is None:
        raise ValueError(
            "Нет разметки CP2. Используй tools/kaggle_ready.py или прикрепи JSON формы как приватный Input. GPU-инференс не начат."
        )
    grades = select_primary(rows, state) if count is None else select_test(state, rows, count)
    lexical = np.load(assets / "lexical.npz", allow_pickle=False)
    ids = lexical["film_ids"]
    allq = lexical["qids"].tolist()
    orders = lexical["ranks"]
    texts = load(assets / "data/queries/texts.json")
    if orders.shape != (len(allq), 3, len(ids)) or set(allq) != set(texts):
        raise ValueError("Bad BM25 run alignment")
    dev = [
        r["qid"]
        for r in rows
        if r["split"] == "dev" and state["answers"].get(r["qid"], {}).get("status") == "yes"
    ][:20]
    chosen = dev + list(grades)
    baselines = {q: orders[allq.index(q)] for q in chosen}
    metrics = {}
    for j, name in [(0, "B0"), (1, "B1")]:
        details = {q: evaluate(ids[baselines[q][j]].tolist(), rel) for q, rel in grades.items()}
        metrics[name] = aggregate(list(details.values()))
        dump(out / "cp2" / f"{name}-per-query.json", details)
    dump(out / "cp2" / "metrics.json", metrics)
    dump(out / "cp2" / "queries.json", list(grades))
    with (out / "cp2/qrels.tsv").open("w") as f:
        f.write("qid\tmovie_id\tgrade\n")
        for q, rel in grades.items():
            for i, g in sorted(rel.items()):
                f.write(f"{q}\t{i}\t{g}\n")
    print(
        "CP2:",
        len(grades),
        "fully judged test queries;",
        len(dev),
        "confirmed dev queries.",
        flush=True,
    )
    print(metrics, flush=True)
    return ids, {q: texts[q] for q in chosen}, baselines, grades, rows


def save_table(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def benchmark(cases, model):
    import torch

    model.run(cases[: min(4, len(cases))])
    if model.device == "cuda":
        torch.cuda.synchronize()
    t = time.monotonic()
    model.run(cases)
    if model.device == "cuda":
        torch.cuda.synchronize()
    return {
        "examples": len(cases),
        "per_second": len(cases) / max(time.monotonic() - t, 1e-8),
        "batch": model.batch,
    }


def run_models(
    assets,
    out,
    ids,
    plots,
    names,
    texts,
    lexical,
    grades,
    rows,
    device,
    *,
    window=WINDOW,
    overlap=OVERLAP,
    restore=None,
):
    import torch
    import transformers

    from .neural_models import Frozen, cached_array, digest, pack_plots

    t0 = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if device == "cuda":
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cuda.matmul.allow_tf32 = False
    else:
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    meta = {
        "seed": SEED,
        "window": window,
        "overlap": overlap,
        "precision": "fp32",
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "transformers": transformers.__version__,
        "device": device,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "film_count": len(ids),
        "revisions": load(assets / "model_sources.json"),
    }
    dump(out / "environment.json", meta)
    source = hashlib.sha256()
    source.update(str((window, overlap)).encode())
    for p in sorted(Path(__file__).parent.glob("neural_*.py")):
        source.update(p.read_bytes())
    key = digest(
        [
            meta,
            source.hexdigest(),
            load(assets / "manifest.json"),
            ids.tolist(),
            [hashlib.sha256(s.encode()).hexdigest() for s in plots],
        ]
    )[:20]
    cache = out / "cache" / key
    cache.mkdir(parents=True, exist_ok=True)
    if restore:
        prior = Path(restore) / "cache" / key
        if prior.is_dir() and prior.resolve() != cache.resolve():
            shutil.copytree(prior, cache, dirs_exist_ok=True)
    enc = Frozen(assets / "models/encoder", device)
    ce = Frozen(assets / "models/reranker", device, True)

    tok = lambda text: ce.tok.encode(text, add_special_tokens=False)
    question = tok("How many people live in Berlin?")
    probe = ce.run(
        [
            (question, tok("Berlin has a population of 3,520,031 registered inhabitants.")),
            (question, tok("A child tied a ribbon to a paper boat.")),
        ]
    )
    if not np.isfinite(probe).all() or probe[0] <= probe[1]:
        raise RuntimeError("Cross-encoder preflight failed")
    probe_vec = enc.run([(enc.tok.encode("A paper boat.", add_special_tokens=False),)])
    if not np.isfinite(probe_vec).all() or not np.isclose(np.linalg.norm(probe_vec), 1, atol=2e-4):
        raise RuntimeError("Encoder preflight failed")
    meta["preflight_logits"] = probe.tolist()
    flat, win, whole, spans, starts = pack_plots(enc.tok, plots, window, overlap)

    np.savez_compressed(
        out / "passage-map.npz", film_ids=ids, starts=starts, char_offsets=spans, token_ranges=win
    )

    def inputs(layout, a, b):
        return [(flat[l:r],) for l, r in layout[a:b]]

    sample = np.linspace(0, len(win) - 1, min(96, len(win)), dtype=int)
    meta["encoding_benchmark"] = benchmark(inputs(win[sample], 0, len(sample)), enc)
    vec = cached_array(cache, "passages", len(win), WIDTH, lambda a, b: enc.run(inputs(win, a, b)))
    if not np.allclose(np.linalg.norm(vec, axis=1), 1, atol=2e-4):
        raise ValueError("Embedding normalization")

    first = vec[starts].copy()
    different = np.flatnonzero(np.any(whole != win[starts], axis=1))
    if len(different):
        first[different] = cached_array(
            cache,
            "prefix_extra",
            len(different),
            WIDTH,
            lambda a, b: enc.run(inputs(whole[different[a:b]], 0, b - a)),
        )
    mean = np.add.reduceat(vec, starts, axis=0)
    mean /= np.maximum(np.linalg.norm(mean, axis=1, keepdims=True), 1e-12)
    np.save(out / "prefix_vectors.npy", first)
    np.save(out / "mean_vectors.npy", mean)

    original = list(texts)
    variants = {}
    for q, s in texts.items():
        variants[q] = s
        short = rewrite_query(s)
        if short != s.strip():
            variants[q + "~"] = short
    qids = list(variants)
    qvec = enc.run(
        [(enc.tok.encode(variants[q], add_special_tokens=False, verbose=False),) for q in qids]
    )
    np.save(out / "query_vectors.npy", qvec)
    dump(out / "query_order.json", qids)
    enc = None
    if device == "cuda":
        torch.cuda.empty_cache()

    orders = {}
    best = {}
    dense = {}
    ticks = {}
    for j, q in enumerate(qids):
        t = time.monotonic()
        scores, winning = passages_to_films(vec @ qvec[j], starts)
        rank = order_scores(scores, ids)
        best[q] = winning
        dense[q] = rank
        if q in texts:
            b0, b1, _ = lexical[q]
            orders[q] = {
                "B0": b0,
                "B1": b1,
                "D0-prefix": order_scores(first @ qvec[j], ids),
                "Dmean": order_scores(mean @ qvec[j], ids),
                "D1-MaxP": rank,
                "Hybrid-RRF": fuse([b1, rank], ids),
            }
        ticks[q] = time.monotonic() - t
    tasks = []
    blocks = {}

    for q in original:
        short = q + "~"
        if short in variants:
            short_rank = fuse([lexical[q][2], dense[short]], ids)
            orders[q]["Rewrite-only"] = short_rank
            pooled = fuse([orders[q]["Hybrid-RRF"], short_rank], ids)
        else:
            orders[q]["Rewrite-only"] = orders[q]["Hybrid-RRF"]
            pooled = orders[q]["Hybrid-RRF"]
        orders[q]["Rewrite-RRF"] = pooled

        unique = list(
            dict.fromkeys(int(i) for run in [orders[q]["Hybrid-RRF"], pooled] for i in run[:100])
        )
        blocks[q] = {i: len(tasks) + n for n, i in enumerate(unique)}
        for i in unique:
            tasks.append((q, i, int(best[q][i])))
    qce = {q: ce.tok.encode(texts[q], add_special_tokens=False, verbose=False) for q in original}

    def ce_inputs(tasks):
        snippets = [plots[i][spans[c][0] : spans[c][1]] for _, i, c in tasks]
        tokens = ce.tok(snippets, add_special_tokens=False, truncation=False, verbose=False)[
            "input_ids"
        ]
        return [(qce[q], b) for (q, _, _), b in zip(tasks, tokens)]

    sample = np.linspace(0, len(tasks) - 1, min(40, len(tasks)), dtype=int)
    meta["rerank_benchmark"] = benchmark(ce_inputs([tasks[i] for i in sample]), ce)
    ce_name = "ce-" + digest([texts, tasks])[:20]
    logits = cached_array(
        cache, ce_name, len(tasks), 1, lambda a, b: ce.run(ce_inputs(tasks[a:b])), shard=256
    )

    pairs = [
        dict(qid=q, film_id=int(ids[i]), chunk=c, logit=float(s))
        for (q, i, c), s in zip(tasks, logits)
    ]
    dump(out / "ce_pairs.json", pairs)
    for q in original:
        for origin, prefix in [("Hybrid-RRF", "CE"), ("Rewrite-RRF", "Rewrite-CE")]:
            order = orders[q][origin]
            vals = [logits[blocks[q][int(i)]] for i in order[:100]]
            for depth in (10, 20, 50, 100):
                orders[q][f"{prefix}@{depth}"] = rerank_prefix(order, vals, depth)
    top = {}
    score_rows = []
    pending = []
    records = []
    for q in original:
        top[q] = {}
        judged = grades.get(q, {})
        union = set()
        for method, r in orders[q].items():
            top[q][method] = [int(ids[i]) for i in r[:100]]
            union.update(top[q][method][:10])
            if q in grades:
                met = evaluate(ids[r].tolist(), judged)
                records.append(
                    dict(
                        qid=q,
                        system=method,
                        **met,
                        judged_at_10=sum(i in judged for i in top[q][method][:10]) / 10,
                    )
                )
        if q in grades:
            unknown = sorted(union - set(judged))
            np.random.default_rng(
                int(hashlib.sha256(q.encode()).hexdigest()[:8], 16) + SEED
            ).shuffle(unknown)
            for movie in unknown:
                i = int(np.searchsorted(ids, movie))
                c = int(best[q][i])
                a, b = spans[c]
                pending.append(
                    dict(
                        qid=q,
                        movie_id=movie,
                        query=texts[q],
                        title=names[i][0],
                        evidence=plots[i][a:b],
                        plot=plots[i],
                        grade="",
                    )
                )
    methods = list(orders[original[0]])
    for method in methods:
        sub = [r for r in records if r["system"] == method]
        summary = {
            k: float(np.mean([r[k] for r in sub]))
            for k in sub[0]
            if k not in ["qid", "system", "target_rank"]
        }
        score_rows.append(dict(system=method, **summary))

    np.savez_compressed(
        out / "full-rankings.npz",
        film_ids=ids,
        query_ids=original,
        systems=methods,
        **{m: np.stack([orders[q][m] for q in original]).astype(np.int32) for m in methods},
    )

    dev_targets = {
        r["qid"]: int(r["candidate_id"]) for r in rows if r["split"] == "dev" and r["qid"] in orders
    }
    if dev_targets:
        from .metrics import target_metrics

        save_table(
            out / "dev_known_item.csv",
            [
                dict(qid=q, system=m, **target_metrics(ids[r].tolist(), dev_targets[q]))
                for q in dev_targets
                for m, r in orders[q].items()
            ],
        )
    dump(out / "top100.json", top)
    save_table(out / "metrics_cp2_pool.csv", score_rows)
    save_table(out / "per_query_cp2_pool.csv", records)
    if pending:
        save_table(out / "pool_extension.csv", pending)
    else:
        (out / "pool_extension.csv").write_text("qid,movie_id,query,title,evidence,plot,grade\n")
    dump(out / "rewrites.json", {q: variants.get(q + "~", texts[q]) for q in original})
    dump(
        out / "timings.json",
        {"exact_retrieve_seconds_per_query": ticks, "elapsed_seconds": time.monotonic() - t0},
    )
    meta.update(
        chunks=len(win),
        ce_pairs=len(tasks),
        changed_queries=len(variants) - len(original),
        test_queries=len(grades),
        unjudged_new_pairs=len(pending),
        cache_key=key,
    )
    dump(out / "environment.json", meta)
    print("FINISHED. Preliminary results on CP2 judgments; unseen items require manual repooling.")
    for s in score_rows:
        print(s["system"], round(s["nDCG@10"], 4), round(s["Hit@10"], 4))
    return score_rows
