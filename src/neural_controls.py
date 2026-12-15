from collections import Counter

import numpy as np

from .bm25 import idf, query_terms, term_weight, tokenize
from .neural_core import order_scores

CASES = [
    (
        232711,
        "A man finds out everyone around him has been acting his entire life",
        "television show",
        "scientific experiment",
    ),
    (
        2750041,
        "A man cannot remember what just happened and leaves himself reminders",
        "tattoos",
        "voice recorder",
    ),
    (
        142327,
        "A guy wakes up to the same morning over and over in a small town",
        "weatherman",
        "dentist",
    ),
    (
        14941280,
        "A tiny animal secretly helps a young man cook in a fancy restaurant",
        "rat",
        "squirrel",
    ),
    (
        676909,
        "A traveler cannot enter the country or go home so he starts living inside the building",
        "airport",
        "train station",
    ),
    (
        11659396,
        "An old man takes his entire house on a trip with a kid who accidentally comes along",
        "balloons",
        "helicopter",
    ),
    (
        44501,
        "A man stranded alone for years talks to an object as if it were his friend",
        "volleyball",
        "basketball",
    ),
    (
        70091,
        "A girl has to work in a strange place after her parents turn into animals",
        "bathhouse",
        "circus",
    ),
    (
        23270459,
        "A team enters layers of sleep to plant an idea in another person",
        "spinning top",
        "pocket watch",
    ),
    (30625, "A prisoner secretly spends years making a way out of his cell", "poster", "mirror"),
]


def controls(ids, plots, cfg, cases=CASES):
    questions = {}
    targets = {}
    for film, base, true, false in cases:
        if film not in ids:
            raise ValueError(f"Control target missing: {film}")
        for variant, s in [
            ("absent", base),
            ("true", base + " " + true),
            ("false", base + " " + false),
        ]:
            q = f"control-{film}-{variant}"
            questions[q] = s
            targets[q] = (film, variant)

    features = {t: np.zeros(len(ids), np.int32) for q in questions.values() for t in query_terms(q)}
    lengths = np.empty(len(ids), np.int32)
    for i, p in enumerate(plots):
        words = tokenize(p)
        lengths[i] = len(words)
        for t, n in Counter(x for x in words if x in features).items():
            features[t][i] = n
    weights = {}
    stop = set(cfg["stopwords"].split())
    for t, tf in features.items():
        mask = tf > 0
        weights[t] = np.zeros(len(ids), np.float64)
        if mask.any():
            weights[t][mask] = term_weight(
                tf[mask],
                lengths[mask],
                lengths.mean(),
                idf(len(ids), int(mask.sum())),
                cfg["k1"],
                cfg["b"],
            )
    lex = {}
    for q, s in questions.items():

        def rank(drop):
            scores = np.zeros(len(ids), np.float64)
            for t in query_terms(s, drop):
                scores += weights[t]
            return order_scores(scores, ids).astype("int32")

        b1 = rank(stop)
        lex[q] = [rank(()), b1, b1]
    return questions, lex, targets


def score_controls(path, targets):
    from .neural_pipeline import save_table

    with np.load(path / "full-rankings.npz") as runs:
        ids = runs["film_ids"]
        lookup = {q: i for i, q in enumerate(runs["query_ids"])}
        details = []
        report = []
        for m in ("B0", "B1", "D0-prefix", "Dmean", "D1-MaxP", "Hybrid-RRF", "CE@20", "CE@100"):
            order = runs[m]
            variants = {}
            for q, (film, v) in targets.items():
                rank = int(np.flatnonzero(ids[order[lookup[q]]] == film)[0]) + 1
                details.append(
                    dict(
                        qid=q,
                        film_id=film,
                        variant=v,
                        system=m,
                        target_rank=rank,
                        rr=1 / rank,
                        hit10=int(rank <= 10),
                    )
                )
                variants.setdefault(film, {})[v] = rank
            for left, right in [("true", "absent"), ("false", "absent"), ("false", "true")]:
                pair = [(vals[left], vals[right]) for vals in variants.values()]
                report.append(
                    dict(
                        system=m,
                        comparison=f"{left} minus {right}",
                        film_count=len(pair),
                        delta_Hit10=float(np.mean([int(a <= 10) - int(b <= 10) for a, b in pair])),
                        delta_RR=float(np.mean([1 / a - 1 / b for a, b in pair])),
                    )
                )
    save_table(path / "controlled_per_query.csv", details)
    save_table(path / "controlled_paired.csv", report)
