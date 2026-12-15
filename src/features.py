import collections
import json
import math
import re
from functools import lru_cache

import numpy as np

from .bm25 import idf, term_weight, tokenize
from .corpus import read_json

META = set(
    """a able about actor actress actually again ago all almost already also always am an and another any anyone anything appreciate are around as at back be because been being believe bit but by called came can cannot cant certain channel character characters color colour could couldn d definitely description details did didn didnt different do does doesn doesnt don early either else english even exactly fairly few film films find for forgot forgotten found from get gets getting goes going good got guess guys had has have he help her here hey hi him his hope how however i idea idk if im in into is isn it its just know late like ll looking m made main may maybe me memory mid might more movie movies much must my myself name next of on one only or other our out part perhaps played please plot possible possibly pretty probably quite re really recall recollect remember rest s saw say scene scenes search searching see seem seems seen she should show so some somehow someone something sorry sort still story such sure t tell than thank thanks that thats the their them then there these they thing things think this those through time title to too trying tv understand up us used vaguely ve very vividly want was wasn watch watched watching way we well were what when where which who why will with words would year years you your""".split()
)


def clean(text):
    s = re.sub(r"https?://\S+", " ", text.lower())
    parts = re.split(r"(?<=[?.!])\s+|\n+", s)
    keep = []
    for p in parts:
        if re.search(
            r"\b(?:not the one i was looking for|movies (?:that )?i have already|films i.ve ruled out)",
            p,
        ):
            break
        if (
            re.search(
                r"\b(?:thanks? (?:you|in advance)|please help|help me (?:out|find|remember)|driving me crazy)\b",
                p,
            )
            and len(p.split()) < 18
        ):
            continue
        keep.append(p)
    return " ".join(keep) or text


def content(text):
    terms = [w for w in tokenize(clean(text)) if len(w) > 1 and w not in META and not w.isdigit()]
    return terms or tokenize(text)


def prepare_postings(ids, queries, index):
    from nltk.stem.snowball import SnowballStemmer

    stem = lru_cache(None)(SnowballStemmer("english").stem)
    needed = {w for t in queries for w in tokenize(t)}
    stems = {stem(w) for w in needed}
    offsets = read_json(index / "offsets.json")
    postings = {}
    groups = collections.defaultdict(list)

    for term in offsets:
        key = stem(term)
        if key in stems:
            groups[key].append(term)
    with (index / "postings.jsonl").open("rb") as f:
        for key, terms in groups.items():
            idx = []
            cnt = []
            for t in terms:
                f.seek(offsets[t])
                i, tf = np.array(json.loads(f.readline()), dtype=np.int64).T
                j = np.searchsorted(ids, i)
                assert np.array_equal(ids[j], i)
                if t in needed:
                    postings[t] = (j, tf)
                idx.append(j)
                cnt.append(tf)
            if len(terms) == 1:
                postings["#" + key] = (idx[0], cnt[0])
            else:
                counts = np.bincount(np.concatenate(idx), weights=np.concatenate(cnt))
                j = np.flatnonzero(counts)
                postings["#" + key] = (j, counts[j])
    return stem, postings


def lexical(terms, postings, lengths, b=0.75, repeat=False, k1=1.5):
    scores = np.zeros(len(lengths))
    avgdl = lengths.mean()
    for term, count in collections.Counter(terms).items():
        if term not in postings:
            continue
        j, tf = postings[term]
        weight = idf(len(lengths), len(j))
        query_weight = 1 + math.log(count) if repeat else 1.0
        scores[j] += term_weight(tf, lengths[j], avgdl, weight, k1, b) * query_weight
    return scores
