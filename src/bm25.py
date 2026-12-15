import json
import math
import re
from collections import Counter, defaultdict

from .corpus import read_json, write_json

TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text):
    return TOKEN.findall(text.lower())


def query_terms(query, stopwords=()):
    return [t for t in dict.fromkeys(tokenize(query)) if t not in stopwords]


def build_index(documents, folder):
    folder.mkdir(parents=True, exist_ok=True)
    postings = defaultdict(list)
    lengths = {}
    for doc_id, plot in documents:
        if doc_id in lengths:
            raise ValueError(f"Повтор ID {doc_id}")
        words = tokenize(plot)
        lengths[doc_id] = len(words)
        for term, tf in Counter(words).items():
            postings[term].append((doc_id, tf))
    if not sum(lengths.values()):
        raise ValueError("Пустой корпус")

    offsets = {}
    with (folder / "postings.jsonl").open("wb") as f:
        for term, items in postings.items():
            offsets[term] = f.tell()
            f.write(json.dumps(items, separators=(",", ":")).encode() + b"\n")
    write_json(folder / "lengths.json", lengths)
    write_json(folder / "offsets.json", offsets)


def idf(n, df):
    return math.log1p((n - df + 0.5) / (df + 0.5))


def term_weight(tf, doc_len, avgdl, term_idf, k1, b):
    norm = 1 - b + b * doc_len / avgdl
    return term_idf * (k1 + 1) * tf / (tf + k1 * norm)


class BM25:
    def __init__(self, folder, k1=1.5, b=0.75):
        if not (k1 > 0 and math.isfinite(k1) and 0 <= b <= 1):
            raise ValueError("Нужны k1 > 0 и 0 ≤ b ≤ 1")
        self.k1, self.b = k1, b
        self.path = folder / "postings.jsonl"
        self.offsets = read_json(folder / "offsets.json")
        self.lengths = {int(i): n for i, n in read_json(folder / "lengths.json").items()}
        self.n = len(self.lengths)
        self.avgdl = sum(self.lengths.values()) / self.n
        self.doc_ids = sorted(self.lengths)

    def contributions(self, query, stopwords=()):
        with self.path.open("rb") as f:
            for term in query_terms(query, stopwords):
                if term not in self.offsets:
                    continue
                f.seek(self.offsets[term])
                posting = json.loads(f.readline())
                weight = idf(self.n, len(posting))
                for doc_id, tf in posting:
                    value = term_weight(
                        tf, self.lengths[doc_id], self.avgdl, weight, self.k1, self.b
                    )
                    yield doc_id, term, tf, weight, value

    def search(self, query, stopwords=(), full=False):
        scores = defaultdict(float)
        for doc_id, _, _, _, value in self.contributions(query, stopwords):
            scores[doc_id] += value
        ranking = sorted(scores, key=lambda i: (-scores[i], i))

        if full:
            ranking.extend(i for i in self.doc_ids if i not in scores)
        return ranking, dict(scores)

    def explain(self, query, ids, stopwords=()):
        selected = set(ids)
        result = {i: [] for i in selected}
        for i, term, tf, weight, value in self.contributions(query, stopwords):
            if i in selected:
                result[i].append((term, tf, weight, value))
        return result
