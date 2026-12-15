import argparse
from pathlib import Path

from src.bm25 import BM25, build_index
from src.corpus import (
    CONFIG,
    INDEX,
    RESULTS,
    SOURCES,
    SPLIT,
    load_split,
    plots,
    prepare_queries,
    prepare_sources,
    read_json,
    sha256,
    titles,
    write_json,
)
from src.judgments import select_test
from src.metrics import aggregate, evaluate, target_metrics
from src.sampling import sample


def experiment(judgments=None, count=30):
    config = read_json(CONFIG)
    rows = load_split()
    qrels = select_test(read_json(judgments), rows, count) if judgments else {}
    mode = f"cp2-{count}" if judgments else "dev-proxy"
    out = RESULTS / mode
    prepare_sources()
    queries = prepare_queries(rows)
    print("Строю инвертированный индекс по сюжетам…", flush=True)
    build_index(plots(), INDEX)
    engine = BM25(INDEX, config["k1"], config["b"])
    write_json(
        INDEX / "titles.json",
        {i: [title, year] for i, title, year in titles() if i in engine.lengths},
    )
    print(
        f"Документов: {engine.n}, словарь: {len(engine.offsets)}, avgdl: {engine.avgdl:.3f}",
        flush=True,
    )
    selected, rng = sample(engine.lengths, config["seed"])
    if selected != [{k: v for k, v in row.items() if k != "pool"} for row in rows]:
        raise ValueError("Очередь расходится с зафиксированной версией разметки")
    variants = {"B0": set(), "B1": set(config["stopwords"].split())}
    metrics = {v: {} for v in variants}
    runs = {v: {} for v in variants}
    for number, row in enumerate(rows, 1):
        qid = row["qid"]

        pooled = {int(row["candidate_id"])}
        for name, stop in variants.items():
            ranking, scores = engine.search(queries[qid], stop, full=True)
            top = ranking[: config["pool_depth"]]
            if any(i not in scores for i in top):
                raise ValueError(f"{qid}: слишком мало ненулевых совпадений")
            pooled.update(top)
            if judgments and qid in qrels:
                metrics[name][qid] = evaluate(ranking, qrels[qid])
            elif not judgments and row["split"] == "dev":

                metrics[name][qid] = target_metrics(
                    ranking[: len(scores)], int(row["candidate_id"])
                )
            else:
                continue
            runs[name][qid] = [[i, scores.get(i, 0.0)] for i in ranking[:100]]
        shuffled = sorted(pooled)
        rng.shuffle(shuffled)
        if shuffled != list(map(int, row["pool"])):
            raise ValueError(f"{qid}: изменился пул. Проверь конфиг, токенизацию и версию данных.")
        if number % 20 == 0:
            print(f"Проверены пулы {number}/{len(rows)}", flush=True)
    summary = {v: aggregate(list(values.values())) for v, values in metrics.items()}
    manifest = {
        "mode": mode,
        "config": config,
        "n_docs": engine.n,
        "avgdl": engine.avgdl,
        "vocabulary": len(engine.offsets),
        "query_count": len(metrics["B0"]),
        "pools_checked": len(rows),
        "sha256": {p.name: sha256(p) for p in [*SOURCES, SPLIT, CONFIG]},
    }
    if judgments:
        manifest["sha256"]["judgments"] = sha256(judgments)
        out = out / sha256(judgments)[:12]
        out.mkdir(parents=True, exist_ok=True)
        with (out / "qrels_cp2.tsv").open("w", encoding="utf-8") as f:
            f.write("qid\tmovie_id\tgrade\n")
            for qid, grades in qrels.items():
                for i, grade in sorted(grades.items()):
                    f.write(f"{qid}\t{i}\t{grade}\n")
        write_json(out / "queries.json", {q: queries[q] for q in qrels})
    else:
        print("Диагностика по автоматическим соответствиям dev. Это не CP2.")
    write_json(out / "manifest.json", manifest)
    write_json(out / "metrics.json", summary)
    write_json(out / "per_query.json", metrics)
    write_json(out / "top100.json", runs)
    for name, values in summary.items():
        print(name, " ".join(f"{k}={v:.5f}" for k, v in values.items()))
    print("Результаты:", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Полная пересборка лексического эксперимента. См. README.md."
    )
    parser.add_argument("--judgments", type=Path, help="JSON из формы. Без файла только dev-proxy.")
    parser.add_argument("--count", type=int, choices=(20, 30), default=30)
    args = parser.parse_args()
    try:
        experiment(args.judgments, args.count)
    except (OSError, ValueError) as error:
        parser.error(str(error))
