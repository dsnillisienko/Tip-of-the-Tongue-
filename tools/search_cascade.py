import argparse
from pathlib import Path
import numpy as np
import torch

from search_hybrid import search
from dev_cascade import content, Frozen, head_tail, reorder, RESULTS


def rerank(text, candidates, ce):
    encode = lambda t: ce.tok.encode(t, add_special_tokens=False, verbose=False)
    q = head_tail(encode(" ".join(content(text))), 29)
    scores = ce.run([(q, encode(item[-1])[:177]) for item in candidates])
    if not np.isfinite(scores).all():
        raise ArithmeticError("Invalid scores")
    order = reorder(np.arange(len(candidates)), scores, len(candidates), True)
    for i in order:
        yield candidates[i], int(i + 1), float(scores[i])


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Optional stem-rrf + MiniLM CE ranked by equal RRF on the first 20 films."
    )
    p.add_argument("query")
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--run", type=Path, default=RESULTS / "kaggle-v3")
    p.add_argument("--device", default="cpu")
    p.add_argument("-k", type=int, default=10, choices=range(1, 21))
    p.add_argument("--evidence", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(20260605)
    items = list(search(a.query, a.run, a.models, k=20))
    ce = Frozen(a.models / "reranker", a.device, classifier=True)
    for rank, ((mid, title, year, b, d, scene), original, score) in enumerate(
        rerank(a.query, items, ce), 1
    ):
        if rank > a.k:
            break
        print(f"{rank}. {title} ({year}) · {mid} · hybrid #{original} · CE logit {score:.3f}")
        if a.evidence:

            tokens = ce.tok(
                scene,
                add_special_tokens=False,
                return_offsets_mapping=True,
                verbose=False,
            )["offset_mapping"]
            print(scene[: tokens[:177][-1][1]] if tokens else "", "\n")
