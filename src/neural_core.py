import re

import numpy as np

SEED = 20260605
WINDOW = 192
OVERLAP = 48
WIDTH = 384
FUSION_K = 60
SHARD = 2048


def window_ranges(n, size=WINDOW, overlap=OVERLAP):
    if not 0 <= overlap < size:
        raise ValueError("Пересечение должно быть от 0 до длины окна, не включая её")
    start = 0
    while True:
        end = min(n, start + size)
        yield start, end
        if end >= n:
            return
        start = end - overlap


def head_tail(ids, limit):
    if limit < 1:
        raise ValueError("Лимит токенов должен быть положительным")
    if len(ids) <= limit:
        return list(ids)
    if limit == 1:
        return list(ids[:1])
    tail = limit // 2
    return list(ids[: limit - tail]) + list(ids[-tail:])


def rewrite_query(text):
    parts = re.split(r"(?<=[.!?])\s+|\s*;\s*", text.strip())
    marker = r"(?i)\b(?:i (?:think|guess|believe)|maybe|perhaps|(?:i(?: am|'m|’m) )?not sure)\b"
    kept = []
    for s in parts:
        clauses = re.split(r",\s+(?=(?:i think|i guess|i believe|maybe|perhaps)\b)", s, flags=re.I)
        kept.extend(c for c in clauses if not re.search(marker, c))
    result = " ".join(kept).strip()
    return result if len(result.split()) >= 4 else text.strip()


def order_scores(scores, ids):
    return np.lexsort((ids, -scores))


def passages_to_films(passage_scores, starts):
    maximum = np.maximum.reduceat(passage_scores, starts)
    lengths = np.diff(np.r_[starts, len(passage_scores)])
    tied = np.flatnonzero(passage_scores == np.repeat(maximum, lengths))
    first = tied[np.searchsorted(tied, starts)]
    return maximum, first


def fuse(runs, ids, depth=100, k=FUSION_K):
    votes = {}
    for run in runs:
        for rank, i in enumerate(run[:depth], 1):
            i = int(i)
            votes[i] = votes.get(i, 0.0) + 1 / (k + rank)
    prefix = sorted(votes, key=lambda i: (-votes[i], int(ids[i])))
    return np.array(prefix + [int(i) for i in runs[0] if i not in votes], dtype=np.int32)


def rerank_prefix(order, logits, depth):
    n = min(len(order), depth)
    if len(logits) < n:
        raise ValueError("Не хватает скоров cross-encoder")
    return np.r_[order[:n][np.argsort(-np.asarray(logits[:n]), kind="stable")], order[n:]]


def select_primary(rows, state):
    from .judgments import select_test

    if state is None:
        raise ValueError(
            "Для CP2 добавь decisions.json или собери ноутбук через tools/kaggle_ready.py"
        )
    try:
        result = select_test(state, rows, 30)
    except ValueError:
        result = select_test(state, rows, 20)
    return result


def zscore(x):
    return (x - x.mean()) / max(x.std(), 1e-9)


def reorder(base, scores, depth, prior):
    depth = min(depth, len(base))
    if len(scores) < depth:
        raise ValueError("Недостаточно оценок реранкера")
    scores = np.asarray(scores)
    if prior:
        order = np.argsort(-scores[:depth], kind="stable")
        initial_rank = np.arange(1, depth + 1)
        ce_rank = np.argsort(order) + 1
        scores = 1 / (FUSION_K + initial_rank) + 1 / (FUSION_K + ce_rank)
    return rerank_prefix(base, scores, depth)
