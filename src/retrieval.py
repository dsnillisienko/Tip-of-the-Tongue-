import json
from pathlib import Path

import numpy as np
import torch
from nltk.stem.snowball import SnowballStemmer

from .bm25 import idf, term_weight
from .corpus import DATA, INDEX, MOVIES, RESULTS, plots, read_json, sha256
from .features import META, content
from .neural_core import SEED, order_scores, reorder, zscore
from .neural_models import Frozen
from .splade import CONFIG, WEIGHTS, LIMIT, Sparse

HUB = Path.home() / ".cache/huggingface/hub"
ENCODER = (
    HUB
    / "models--sentence-transformers--all-MiniLM-L6-v2/snapshots/1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
)
RERANKER = (
    HUB
    / "models--cross-encoder--ms-marco-MiniLM-L-6-v2/snapshots/233902d25c440f23af6f7d6e94d2946bac0bee0a"
)


def sparse_scores(q, offsets, rows, weights, n):
    scores = np.zeros(n, dtype=np.float32)
    for term in np.flatnonzero(q):
        left, right = offsets[term : term + 2]
        scores[rows[left:right]] += q[term] * weights[left:right]
    return scores


def merge_scores(bm25, dense, sparse):
    return zscore(bm25) + zscore(dense) + zscore(sparse)


def load_passages(folder, ids):
    meta = read_json(folder / "environment.json")
    path = folder / "cache" / meta["cache_key"] / "passages"
    files = sorted(path.glob("*.npy"))
    if not files or any(sha256(f) != f.with_suffix(".sha256").read_text().strip() for f in files):
        raise ValueError("Не хватает векторов MiniLM или изменилась контрольная сумма")
    vectors = np.concatenate([np.load(f) for f in files])
    with np.load(folder / "passage-map.npz") as data:
        starts, spans = data["starts"], data["char_offsets"]
        if not np.array_equal(data["film_ids"], ids) or len(vectors) != len(spans):
            raise ValueError("Индекс MiniLM не совпадает с корпусом")
    return vectors, starts, spans


class MovieSearch:
    def __init__(self, models=None, run=RESULTS / "kaggle-v3", device="cpu", rerank=True):
        torch.manual_seed(SEED)
        torch.set_num_threads(4)
        sizes = read_json(INDEX / "lengths.json")
        self.ids = np.array(sorted(map(int, sizes)))
        self.lengths = np.array([sizes[str(i)] for i in self.ids])
        self.avgdl = self.lengths.mean()
        self.titles = read_json(INDEX / "titles.json")
        self.stem = SnowballStemmer("english").stem
        self.offsets = read_json(DATA / "stems/offsets.json")
        self.vectors, self.starts, self.spans = load_passages(run, self.ids)
        self.ends = np.r_[self.starts[1:], len(self.vectors)]
        config = models / "splade" if models else CONFIG
        weights = config / "model.safetensors" if models else WEIGHTS
        with np.load(DATA / "sparse/splade.npz") as data:
            meta = json.loads(data["metadata"].item())
            if (
                not np.array_equal(data["film_ids"], self.ids)
                or meta["weights"] != sha256(weights)
                or meta["corpus"] != sha256(MOVIES)
                or meta["limit"] != LIMIT
                or meta["tokenizer"] != sha256(config / "tokenizer.json")
            ):
                raise ValueError("Индекс SPLADE не совпадает с весами или корпусом")
            self.ptr, self.rows, self.weights = data["offsets"], data["rows"], data["weights"]
        if (
            len(self.ptr) != meta["vocab_size"] + 1
            or self.ptr[-1] != len(self.rows)
            or len(self.rows) != len(self.weights)
            or np.any(np.diff(self.ptr) < 0)
            or not np.isfinite(self.weights).all()
        ):
            raise ValueError("Повреждён индекс SPLADE")
        self.plots = dict(plots())
        self.encoder = Frozen(models / "encoder" if models else ENCODER, device)
        self.splade = Sparse(config, weights, device)
        self.ce = (
            Frozen(models / "reranker" if models else RERANKER, device, True) if rerank else None
        )

    def bm25(self, words):
        scores = np.zeros(len(self.ids))
        with (DATA / "stems/postings.jsonl").open("rb") as f:
            for term in dict.fromkeys(map(self.stem, words)):
                if term not in self.offsets:
                    continue
                f.seek(self.offsets[term])
                ids, tf = np.asarray(json.loads(f.readline())).T
                rows = np.searchsorted(self.ids, ids)
                scores[rows] += term_weight(
                    tf, self.lengths[rows], self.avgdl, idf(len(scores), len(rows)), 1.5, 0.75
                )
        return scores

    def retrieve(self, text):
        words = content(text)
        if not any(w.isalpha() and w not in META for w in words):
            raise ValueError("Опиши сцену по-английски")
        query = " ".join(words)
        bm25 = self.bm25(words)
        ids = self.encoder.tok.encode(query, add_special_tokens=False, verbose=False)
        vector = self.encoder.run([(ids,)])[0]
        similarities = self.vectors @ vector
        dense = np.maximum.reduceat(similarities, self.starts)
        q = self.splade.encode(self.splade.tokens([query], 254))[0]
        sparse = sparse_scores(q, self.ptr, self.rows, self.weights, len(self.ids))
        scores = merge_scores(bm25, dense, sparse)
        return (
            order_scores(scores, self.ids),
            similarities,
            query,
            dict(stem=bm25, dense=dense, splade=sparse),
        )

    def fragment(self, row, window):
        left, right = self.spans[window]
        return self.plots[self.ids[row]][left:right]

    def rerank(self, order, similarities, query, scenes):
        if scenes not in (0, 1, 2, 3):
            raise ValueError("Допустимо от 0 до 3 фрагментов")
        depth = min(20, len(order))
        slices = []
        positions = [0]
        for row in order[:depth]:
            left, right = self.starts[row], self.ends[row]
            best = np.argsort(-similarities[left:right], kind="stable")[: max(scenes, 1)]
            slices.extend(self.fragment(row, left + j) for j in best)
            positions.append(len(slices))
        if not scenes:
            return order, dict(zip(order[:depth], slices))
        if self.ce is None:
            raise ValueError("Создай MovieSearch с rerank=True")
        tokenizer = self.ce.tok
        ids = tokenizer.encode(query, add_special_tokens=False, verbose=False)
        docs = tokenizer(slices, add_special_tokens=False, verbose=False)["input_ids"]
        logits = self.ce.run([(ids, x) for x in docs])
        evidence = {}
        for row, start, end in zip(order, positions, positions[1:]):
            best = start + np.argmax(logits[start:end])
            evidence[row] = slices[best]
        best = np.maximum.reduceat(logits, positions[:-1])
        return reorder(order, best, depth, True), evidence

    def search(self, text, k=10, scenes=0):
        if not 1 <= k <= 20:
            raise ValueError("Выбери k от 1 до 20")
        initial, sims, query, _ = self.retrieve(text)
        order, evidence = self.rerank(initial, sims, query, scenes)
        before = {row: i for i, row in enumerate(initial[:20], 1)}
        result = []
        for rank, row in enumerate(order[:k], 1):
            mid = int(self.ids[row])
            title, year = self.titles.get(str(mid), [str(mid), ""])
            result.append(
                dict(
                    rank=rank,
                    title=title,
                    year=year,
                    movie_id=mid,
                    initial=before[row],
                    scene=evidence[row],
                )
            )
        return result
