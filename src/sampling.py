import csv
import random
import re
from collections import defaultdict
from urllib.parse import unquote, urlsplit

from .corpus import TOT, titles

PILOT_IDS = {232711, 2750041, 142327, 14941280, 676909, 11659396, 44501, 70091, 23270459, 30625}


def match_threads(doc_ids):
    by_title = defaultdict(list)
    for movie_id, title, year in titles():
        if movie_id in doc_ids:
            by_title[title.casefold()].append((movie_id, year))
    threads = {}
    with TOT.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if row["threadURL"] and row["wikipediaURL"] and row["QuestionBody"].strip():
                threads.setdefault(row["threadURL"], row["wikipediaURL"])

    groups = defaultdict(list)
    for thread, wiki in sorted(threads.items()):
        path = urlsplit(wiki).path
        if "/wiki/" not in path:
            continue
        title = unquote(path.split("/wiki/", 1)[1]).replace("_", " ")
        suffix = re.search(r" \((?:(\d{4}) )?film\)$", title)
        year = suffix.group(1) if suffix else None
        if suffix:
            title = title[: suffix.start()]
        ids = [i for i, date in by_title[title.casefold()] if not year or date == year]
        if len(ids) == 1:
            groups[ids[0]].append((thread, wiki))
    return groups


def sample(doc_ids, seed):
    groups = match_threads(doc_ids)

    pilot = set(random.Random(seed).sample(sorted(groups), 80))
    rng = random.Random(seed)
    rows = []
    for split, pool, count in (
        ("test", set(groups) - pilot - PILOT_IDS, 50),
        ("dev", pilot - PILOT_IDS, 30),
    ):
        for n, movie_id in enumerate(rng.sample(sorted(pool), count), 1):
            thread, wiki = rng.choice(groups[movie_id])
            rows.append(
                dict(
                    qid=f"{split}-{n:02}",
                    split=split,
                    thread=thread,
                    wikipedia=wiki,
                    candidate_id=str(movie_id),
                )
            )
    return rows, rng
