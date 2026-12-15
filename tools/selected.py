import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_summary import paired
from src.bm25 import BM25
from src.corpus import CONFIG, DATA, INDEX, RESULTS, ROOT, load_split, read_json, write_json
from src.judgments import select_test
from src.metrics import aggregate, evaluate
from src.neural_core import SEED, order_scores, zscore
from src.neural_pipeline import save_table

OUT = RESULTS / "selected"
NAMES = ["B1", "dense", "base-z", "triple-z", "triple-z-max3-rrf"]


def retrieve(queries, engine):
    config = read_json(CONFIG)
    baseline = BM25(INDEX, config["k1"], config["b"])
    stop = set(config["stopwords"].split())
    if baseline.doc_ids != engine.ids.tolist():
        raise ValueError("У BM25 и MiniLM разные наборы фильмов")
    runs = []
    for text in queries:
        b1, _ = baseline.search(text, stop, full=True)
        order, sims, q, scores = engine.retrieve(text)
        new, _ = engine.rerank(order, sims, q, 3)
        dense = scores["dense"]
        base = zscore(scores["stem"]) + zscore(dense)
        runs.append(
            [
                np.searchsorted(engine.ids, b1),
                order_scores(dense, engine.ids),
                order_scores(base, engine.ids),
                order,
                new,
            ]
        )
    return np.asarray(runs, dtype=np.int32)


def extend(grades, missing, path):
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            key = r["qid"], int(r["movie_id"])
            if key not in missing or key in seen or r["grade"] not in ("0", "1"):
                raise ValueError(f"Проверь пару {key}")
            seen.add(key)
            grades[key[0]][key[1]] = int(r["grade"])
    if seen != missing:
        raise ValueError(f"Осталось {len(missing - seen)} оценок")


def report(queries, grades, ids, rankings, out, filled=None):
    if rankings.shape != (len(queries), len(NAMES), len(ids)) or not np.all(
        np.sort(rankings, axis=2) == np.arange(len(ids))
    ):
        raise ValueError("Нарушен порядок документов")
    runs = ids[rankings]
    missing = {
        (q, int(mid))
        for q, top in zip(queries, runs)
        for mid in np.unique(top[:, :10])
        if mid not in grades[q]
    }
    if missing and filled is None:
        from src.corpus import plots

        names = read_json(INDEX / "titles.json")
        plots_by_id = dict(plots())
        pairs = sorted(missing)
        np.random.default_rng(SEED).shuffle(pairs)
        rows = []
        for q, mid in pairs:
            name, year = names.get(str(mid), (f"Wikipedia ID {mid}", ""))
            rows.append(
                dict(
                    qid=q,
                    movie_id=mid,
                    grade="",
                    query=queries[q],
                    title=name,
                    year=year,
                    plot=plots_by_id[mid],
                )
            )
        missing_path = out / "missing.csv"
        if missing_path.exists():
            with missing_path.open(encoding="utf-8-sig", newline="") as f:
                existing = list(csv.DictReader(f))
            if any(r.get("grade") for r in existing):
                raise ValueError(
                    "В missing.csv уже есть оценки. Сохрани их отдельно и укажи --out для нового прогона."
                )
        save_table(missing_path, rows)
    if filled is not None:
        extend(grades, missing, filled)
    detail = []
    positions = []
    complete = not missing or filled is not None
    for q, systems in zip(queries, runs):
        rel = grades[q]
        (target,) = [i for i, g in rel.items() if g == 2]
        row = dict(qid=q)
        for name, ranking in zip(NAMES, systems):
            rank = np.flatnonzero(ranking == target).item() + 1
            row[name] = rank
            metrics = dict(
                target_MRR=1 / rank, **{f"Hit@{k}": int(rank <= k) for k in (1, 10, 100)}
            )
            if complete:
                metrics = evaluate(ranking.tolist(), rel)
            detail.append(
                dict(
                    qid=q,
                    system=name,
                    judged_at_10=sum(i in rel for i in ranking[:10]) / len(ranking[:10]),
                    **metrics,
                )
            )
        positions.append(row)
    summaries = []
    for name in NAMES:
        values = [
            {k: v for k, v in r.items() if k not in ("qid", "system")}
            for r in detail
            if r["system"] == name
        ]
        summaries.append(dict(system=name, **aggregate(values)))
    save_table(out / "positions.csv", positions)
    save_table(out / "per-query.csv", detail)
    save_table(out / "metrics.csv", summaries)
    write_json(out / "paired.json", paired(positions, "triple-z", "B1", 10))
    print("Новых пар", len(missing), "Полная десятка", complete, flush=True)
    for row in summaries:
        print(row, flush=True)


def run(args):
    grades = select_test(read_json(args.judgments), load_split(), 30)
    texts = read_json(DATA / "queries/texts.json")
    queries = {q: texts[q] for q in grades}
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    path = out / "rankings.npz"
    if args.filled:
        with np.load(path) as z:
            if z["qids"].tolist() != list(queries) or z["systems"].tolist() != NAMES:
                raise ValueError("Проверь версию выдач и запросов")
            ids, rankings = z["ids"], z["rankings"]
        out = out / "expanded"
        out.mkdir(exist_ok=True)
    else:
        from src.retrieval import MovieSearch

        engine = MovieSearch(args.models, args.run, args.device)
        ids = engine.ids
        rankings = retrieve(queries.values(), engine)
        np.savez_compressed(path, ids=ids, rankings=rankings, qids=list(queries), systems=NAMES)
    report(queries, grades, ids, rankings, out, args.filled)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--run",
        type=Path,
        default=(
            RESULTS / "kaggle-v3" if (RESULTS / "kaggle-v3/cache").is_dir() else RESULTS / "rebuild"
        ),
    )
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument(
        "--models", type=Path, default=ROOT / "models" if (ROOT / "models").exists() else None
    )
    p.add_argument("--device", default="cpu")
    p.add_argument("--judgments", type=Path, default=DATA / "judgments/decisions.json")
    p.add_argument("--filled", type=Path)
    run(p.parse_args())
