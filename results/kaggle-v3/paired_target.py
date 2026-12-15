import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

SEED = 20260605


def compare(x, y):
    diff = np.asarray(x, dtype=int) - np.asarray(y, dtype=int)
    wins = int((diff > 0).sum())
    losses = int((diff < 0).sum())
    n = wins + losses

    prob = min(1.0, 2 * sum(math.comb(n, j) for j in range(min(wins, losses) + 1)) / 2**n)
    rng = np.random.default_rng(SEED)
    boots = rng.choice(diff, size=(50000, len(diff)), replace=True).mean(1)
    return dict(
        delta_Hit10=float(diff.mean()),
        wins=wins,
        losses=losses,
        ties=len(diff) - n,
        p_exact=prob,
        paired_bootstrap95=np.quantile(boots, [0.025, 0.975]).tolist(),
    )


def run(folder):
    by = defaultdict(dict)
    test = json.loads((folder / "cp2/queries.json").read_text())
    with (folder / "per_query_cp2_pool.csv").open() as f:
        for r in csv.DictReader(f):
            assert r["qid"] in test and r["qid"] not in by[r["system"]]
            by[r["system"]][r["qid"]] = int(r["target_rank"]) <= 10
    hits = {m: [d[q] for q in test] for m, d in by.items()}
    stats = {f"CE@20 vs {m}": compare(hits["CE@20"], hits[m]) for m in ["B0", "B1"]}
    print(stats)
    (folder / "paired_target.json").write_text(
        json.dumps(
            dict(
                test_size=len(test),
                seed=SEED,
                method="Two-sided exact McNemar on Hit@10 with 50,000 paired bootstrap samples. Secondary to pooled nDCG comparison.",
                comparisons=stats,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
