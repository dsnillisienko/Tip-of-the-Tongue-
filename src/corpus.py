import csv
import hashlib
import json
import tarfile
from pathlib import Path
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
INDEX = DATA / "index"
RESULTS = ROOT / "results"
MOVIES = DATA / "raw/MovieSummaries.tar.gz"
TOT = DATA / "raw/ToT.txt"
SPLIT = DATA / "queries/split.jsonl"
CONFIG = ROOT / "configs/baseline.json"

SOURCES = {
    MOVIES: (
        "https://www.cs.cmu.edu/~ark/personas/data/MovieSummaries.tar.gz",
        "6c3bd3d42046c4b87e2267f2e2599ba6f651b8ad23a8998237c3d2bb338ac559",
    ),
    TOT: (
        "https://raw.githubusercontent.com/microsoft/"
        "Tip-of-the-Tongue-Known-Item-Retrieval-Dataset-for-Movie-Identification/HEAD/ToT.txt",
        "3e52bef296aa9d64502232674c45cddb2f8c7be2a642d4802899671d855c2cee",
    ),
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_sources():
    for path, (url, expected) in SOURCES.items():
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".part")
            urlretrieve(url, tmp)
            if sha256(tmp) != expected:
                raise ValueError(f"Изменился источник {url}. Проверь версию данных.")
            tmp.replace(path)
        if sha256(path) != expected:
            raise ValueError(f"Не совпадает SHA-256 файла {path}")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def plots():
    with tarfile.open(MOVIES) as archive:
        for line in archive.extractfile("MovieSummaries/plot_summaries.txt"):
            movie_id, text = line.decode().rstrip("\r\n").split("\t", 1)
            yield int(movie_id), text


def titles():
    with tarfile.open(MOVIES) as archive:
        for line in archive.extractfile("MovieSummaries/movie.metadata.tsv"):
            movie_id, _, title, date, *_ = line.decode().split("\t")
            yield int(movie_id), title, date[:4]


def load_split():
    rows = [json.loads(line) for line in SPLIT.read_text(encoding="utf-8").splitlines()]
    for key in ("qid", "candidate_id", "thread"):
        if len({r[key] for r in rows}) != len(rows):
            raise ValueError(f"Повтор {key} в разбиении")
    for r in rows:
        if r["split"] not in ("dev", "test") or not r["qid"].startswith(r["split"] + "-"):
            raise ValueError("Некорректный split")
        if r["candidate_id"] not in r["pool"] or len(set(r["pool"])) != len(r["pool"]):
            raise ValueError(f"Некорректный пул {r['qid']}")
    return rows


def prepare_queries(rows):
    threads = {}
    with TOT.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        for row in reader:
            if row["wikipediaURL"] and row["QuestionBody"].strip():
                threads.setdefault(row["threadURL"], row)
    queries = {}
    for r in rows:
        src = threads[r["thread"]]
        if src["wikipediaURL"] != r["wikipedia"]:
            raise ValueError(f"Изменился источник {r['qid']}")
        queries[r["qid"]] = src["QuestionBody"]

    write_json(DATA / "queries/texts.json", queries)
    return queries


def save_table(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
