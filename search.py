import argparse

from src.bm25 import BM25, query_terms
from src.corpus import CONFIG, INDEX, read_json


def main():
    parser = argparse.ArgumentParser(
        description="Поиск по сюжетам и разбор оценки BM25 для каждого результата."
    )
    parser.add_argument("query", help="Английское описание фильма")
    parser.add_argument(
        "--variant",
        choices=("B0", "B1"),
        default="B0",
        help="B0 оставляет весь запрос, B1 убирает стоп-слова",
    )
    parser.add_argument("-k", type=int, default=10)
    parser.add_argument(
        "--explain", action="store_true", help="Показать вклад каждого совпавшего терма"
    )
    args = parser.parse_args()
    if args.k < 1:
        parser.error("k должно быть положительным")
    if not (INDEX / "titles.json").is_file():
        parser.error("Сначала запусти python3 reproduce.py")
    config = read_json(CONFIG)
    engine = BM25(INDEX, config["k1"], config["b"])
    stop = set(config["stopwords"].split()) if args.variant == "B1" else set()
    ranking, scores = engine.search(args.query, stop)
    print(f"{args.variant} · совпадений: {len(ranking)} · документов: {engine.n}")
    if args.explain:
        print("Термы запроса:", ", ".join(query_terms(args.query, stop)) or "∅")
    if not ranking:
        print("Нет совпадений. Попробуй другие английские слова.")
        return
    top = ranking[: args.k]
    names = read_json(INDEX / "titles.json")
    if args.explain:
        parts = engine.explain(args.query, top, stop)
    for pos, i in enumerate(top, 1):
        title, year = names.get(str(i), ["Без названия", ""])
        print(f"{pos:2}. {title} ({year})  ·  ID {i}  ·  BM25 {scores[i]:.5f}")
        if args.explain:
            print(f"    dl={engine.lengths[i]}  avgdl={engine.avgdl:.2f}")
            for term, tf, weight, value in sorted(parts[i], key=lambda t: -t[-1]):
                print(f"    {term:<18} tf={tf:3d}  idf={weight:.5f}  вклад={value:.5f}")


if __name__ == "__main__":
    main()
