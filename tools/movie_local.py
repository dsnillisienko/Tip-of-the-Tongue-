from collections import Counter, defaultdict
from functools import lru_cache
import numpy as np
from movie_signals import inputs, settings, plots, tokenize, lexical


def run(a):
    from nltk.stem.snowball import SnowballStemmer

    ids, texts = inputs(a)
    stem = lru_cache(None)(SnowballStemmer("english").stem)
    queries = [[stem(w) for w in q.split()] for q in texts.values()]
    needed = set(w for seq in queries for w in seq)
    mp = np.load(a.run / "passage-map.npz")
    assert np.array_equal(mp["film_ids"], ids)
    spans = mp["char_offsets"]
    owner = np.repeat(ids, np.diff(np.r_[mp["starts"], len(spans)]))
    docs = dict(plots())
    post = defaultdict(list)
    lengths = []
    for j, (mid, (l, r)) in enumerate(zip(owner, spans)):
        words = tokenize(docs[mid][l:r])
        lengths.append(len(words))
        for w, tf in Counter(x for x in map(stem, words) if x in needed).items():
            post[w].append((j, tf))
    del docs
    data = {w: np.array(v, dtype=np.int32).T for w, v in post.items()}
    sizes = np.array(lengths)
    result = np.stack(
        [np.maximum.reduceat(lexical(query, data, sizes), mp["starts"]) for query in queries]
    )
    np.save(a.cache / "local.npy", result)


if __name__ == "__main__":
    run(settings().parse_args())
