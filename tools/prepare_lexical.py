import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.corpus import DATA, INDEX, CONFIG, read_json
from src.bm25 import BM25
from src.neural_core import rewrite_query


def prepare(output):
    cfg = read_json(CONFIG)
    index = BM25(INDEX, cfg["k1"], cfg["b"])
    ids = np.asarray(index.doc_ids, np.int64)
    qs = read_json(DATA / "queries/texts.json")
    idsq = sorted(qs)
    terms = set(cfg["stopwords"].split())
    rows = []
    for q in idsq:
        text = qs[q].strip()
        other = rewrite_query(text)
        base = index.search(text, full=True)[0]
        second = index.search(text, terms, full=True)[0]
        third = index.search(other, terms, full=True)[0] if other != text else second
        rows.append(np.searchsorted(ids, [base, second, third]).astype("int32"))
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, film_ids=ids, qids=idsq, ranks=np.stack(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    prepare(p.parse_args().output)
