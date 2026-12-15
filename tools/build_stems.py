import sys
from functools import lru_cache
from pathlib import Path

from nltk.stem.snowball import SnowballStemmer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.bm25 import build_index, tokenize
from src.corpus import DATA, INDEX, plots, read_json


def build():
    stem = lru_cache(None)(SnowballStemmer("english").stem)
    docs = ((i, " ".join(map(stem, tokenize(plot)))) for i, plot in plots())
    folder = DATA / "stems"
    build_index(docs, folder)
    if read_json(folder / "lengths.json") != read_json(INDEX / "lengths.json"):
        raise ValueError("Изменилась длина пересказов")
    print(len(read_json(folder / "offsets.json")), "основ")


if __name__ == "__main__":
    build()
