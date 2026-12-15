import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.corpus import DATA, RESULTS, load_split, read_json, write_json
from src.judgments import select_test
from src.metrics import aggregate, evaluate
from src.neural_core import SEED
from src.neural_pipeline import save_table
from tools.selected import NAMES
from audit_summary import paired


def read_grades(path):
    grades = {}
    with path.open(encoding="utf8") as stream:
        for r in csv.DictReader(stream, delimiter="\t"):
            q, i, grade = r["qid"], int(r["movie_id"]), int(r["grade"])
            rel = grades.setdefault(q, {})
            if i in rel or grade not in (0, 1, 2):
                raise ValueError(f"Проверь пару {q} / {i}")
            rel[i] = grade
    if not grades or any(list(rel.values()).count(2) != 1 for rel in grades.values()):
        raise ValueError("Ожидается ровно один целевой фильм у каждого вопроса")
    return grades


def validate(grades, initial, qids, ids, ranks):
    if len(set(qids)) != len(qids) or set(qids) != set(grades) or set(initial) != set(grades):
        raise ValueError("Не совпадают запросы")
    if ranks.shape != (len(qids), len(NAMES), len(ids)) or not np.issubdtype(
        ranks.dtype, np.integer
    ):
        raise ValueError("Проверь форму выдач")
    if not np.all(np.sort(ranks, axis=-1) == np.arange(len(ids))):
        raise ValueError("Не все выдачи являются перестановками")
    corpus = set(ids.tolist())
    if len(ids) != len(corpus):
        raise ValueError("Повторы в индексе")
    for q in qids:
        if not set(grades[q]).issubset(corpus) or not initial[q].items() <= grades[q].items():
            raise ValueError(f"{q} расходится с корпусом или исходными оценками")


def randomization(delta):
    d = np.asarray(delta, dtype=float)
    if not d.size or not np.isfinite(d).all():
        raise ValueError("Пустые или некорректные разности")
    active = d[d != 0]
    obs = abs(active.sum())
    rng = np.random.default_rng(SEED)
    exact = len(active) <= 20
    n = 2 ** len(active) if exact else 100000
    extreme = 0
    for start in range(0, n, 4096):
        b = min(n - start, 4096)
        if exact:
            bits = (np.arange(start, start + b)[:, None] >> np.arange(len(active))) & 1
        else:
            bits = rng.integers(2, size=(b, len(active)))
        values = ((2 * bits - 1) * active).sum(axis=1)
        extreme += int((np.abs(values) >= obs - 1e-12).sum())
    samples = rng.choice(d, size=(50000, len(d))).mean(axis=1)
    return dict(
        n=len(d),
        wins=int((d > 0).sum()),
        losses=int((d < 0).sum()),
        ties=int((d == 0).sum()),
        delta=float(d.mean()),
        exact=exact,
        sign_patterns=n,
        extreme=extreme,
        p_two_sided=extreme / n if exact else (extreme + 1) / (n + 1),
        paired_bootstrap95=np.quantile(samples, [0.025, 0.975]).tolist(),
        seed=SEED,
    )


def measure(qids, grades, ids, ranks, out, strict=True):
    missing = []
    details = []
    positions = []
    for q, matrix in zip(qids, ranks):
        rel = grades[q]
        row = dict(qid=q)
        for name, ix in zip(NAMES, matrix):
            ranked = ids[ix].tolist()
            unknown = [i for i in ranked[:10] if i not in rel]
            missing.extend(dict(qid=q, system=name, movie_id=i) for i in unknown)
            values = evaluate(ranked, rel)
            details.append(
                dict(
                    qid=q, system=name, judged_at_10=1 - len(unknown) / min(10, len(ids)), **values
                )
            )
            row[name] = values["target_rank"]
        positions.append(row)
    out.mkdir(exist_ok=True, parents=True)
    if missing:
        save_table(out / "unjudged.csv", missing)
        if strict:
            raise ValueError("Новые неоценённые документы в топ-10. См. unjudged.csv")
    metrics = []
    for name in NAMES:
        group = [
            {k: v for k, v in r.items() if k not in ("qid", "system")}
            for r in details
            if r["system"] == name
        ]
        metrics.append(dict(system=name, **aggregate(group)))

    def ndcg(name):
        return np.array([r["nDCG@10"] for r in details if r["system"] == name])

    stats = dict(
        hit10=paired(positions, "triple-z", "B1", 10),
        ndcg10=randomization(ndcg("triple-z") - ndcg("B1")),
    )
    save_table(out / "metrics.csv", metrics)
    save_table(out / "per-query.csv", details)
    save_table(out / "positions.csv", positions)
    write_json(out / "significance.json", stats)
    return metrics, len(missing), positions


def hit_changes(positions):
    gained = [r for r in positions if r["B1"] > 10 and r["triple-z"] <= 10]
    available = sum(10 < r["triple-z"] <= 20 for r in positions)
    return gained, available


def calculate(rankings, out, strict=True):
    grades = read_grades(DATA / "judgments/qrels.tsv")
    initial = select_test(read_json(DATA / "judgments/decisions.json"), load_split(), 30)
    with np.load(rankings) as z:
        if z["systems"].tolist() != NAMES:
            raise ValueError("Не совпадает набор систем")
        qids, ids, ranks = z["qids"].tolist(), z["ids"], z["rankings"]
    validate(grades, initial, qids, ids, ranks)
    records = [json.loads(s) for s in (DATA / "queries/test.jsonl").read_text().splitlines()]
    if len(records) != len(qids) or {r["qid"] for r in records} != set(qids):
        raise ValueError("Проверь test.jsonl")
    texts = read_json(DATA / "queries/texts.json")
    if not all(
        r["text"] == texts[r["qid"]] and grades[r["qid"]][r["target"]] == 2 for r in records
    ):
        raise ValueError("Проверь тексты и целевые ID")
    metrics, count, positions = measure(qids, grades, ids, ranks, out, strict)
    gained, available = hit_changes(positions)
    with (out / "new-hits.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["qid", *NAMES])
        writer.writeheader()
        writer.writerows(gained)
    print("Новых попаданий относительно B1", len(gained))
    print("Из них без SPLADE за пределами десятки", sum(r["base-z"] > 10 for r in gained))
    print("Искомых фильмов на местах с 11-го по 20-е", available)
    for r in metrics:
        print(r["system"], *[f"{k}={v:.5f}" for k, v in r.items() if k != "system"])
    target_only = {q: {i: 2 if g == 2 else 0 for i, g in rel.items()} for q, rel in grades.items()}
    measure(qids, target_only, ids, ranks, out / "target-only", strict)
    no_extension = {q: {i: initial[q].get(i, 0) for i in rel} for q, rel in grades.items()}
    measure(qids, no_extension, ids, ranks, out / "cp2-only", strict)
    print("Оценок", sum(map(len, grades.values())), "Новых позиций без оценки", count)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rankings", type=Path, default=RESULTS / "selected/rankings.npz")
    p.add_argument("--out", type=Path, default=RESULTS / "final")
    p.add_argument("--allow-incomplete", action="store_true")
    args = p.parse_args()
    calculate(args.rankings, args.out, not args.allow_incomplete)
