from math import comb, log2
from statistics import mean


def dcg(grades):
    return sum((2**grade - 1) / log2(rank + 1) for rank, grade in enumerate(grades, start=1))


def ndcg_at_k(ranking, grades, k=10):
    ideal = dcg(sorted(grades.values(), reverse=True)[:k])
    if not ideal:
        return 0.0
    return dcg(grades.get(i, 0) for i in ranking[:k]) / ideal


def average_precision(ranking, grades):
    total = sum(g >= 1 for g in grades.values())
    hits, precision_sum = 0, 0.0
    for rank, i in enumerate(ranking, 1):
        if grades.get(i, 0) >= 1:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / total if total else 0.0


def reciprocal_rank(ranking, grades):
    for rank, i in enumerate(ranking, 1):
        if grades.get(i, 0) >= 1:
            return 1 / rank
    return 0.0


def target_metrics(ranking, target):
    try:
        rank = ranking.index(target) + 1
    except ValueError:
        rank = None
    return {
        "target_rank": rank,
        "target_MRR": 1 / rank if rank else 0.0,
        **{f"Hit@{k}": int(rank is not None and rank <= k) for k in (1, 10, 100)},
    }


def evaluate(ranking, grades):
    if len(set(ranking)) != len(ranking):
        raise ValueError("Фильм встречается в выдаче дважды. Объедини фрагменты по movie_id.")
    targets = [i for i, grade in grades.items() if grade == 2]
    if len(targets) != 1:
        raise ValueError("Ожидается один подтверждённый ответ")
    return {
        "nDCG@10": ndcg_at_k(ranking, grades),
        "MAP": average_precision(ranking, grades),
        "MRR": reciprocal_rank(ranking, grades),
        **target_metrics(ranking, targets[0]),
    }


def aggregate(per_query):
    if not per_query:
        raise ValueError("Нет запросов для оценки")
    return {
        key: mean(row[key] for row in per_query) for key in per_query[0] if key != "target_rank"
    }


def paired(rs, method, baseline, cut):
    wins = sum(v[method] <= cut < v[baseline] for v in rs)
    losses = sum(v[baseline] <= cut < v[method] for v in rs)
    discordant = wins + losses
    p = min(
        1.0,
        2 * sum(comb(discordant, i) for i in range(min(wins, losses) + 1)) / 2**discordant,
    )
    return dict(
        method=method,
        baseline=baseline,
        k=cut,
        n=len(rs),
        hits_new=sum(r[method] <= cut for r in rs),
        hits_old=sum(r[baseline] <= cut for r in rs),
        wins=wins,
        losses=losses,
        p_exact=p,
    )
