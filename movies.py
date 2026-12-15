import argparse
from pathlib import Path

from src.corpus import RESULTS, ROOT
from src.retrieval import MovieSearch


def main():
    p = argparse.ArgumentParser(description="Поиск фильма по описанию сцены")
    p.add_argument("query", nargs="?")
    p.add_argument("-k", type=int, choices=range(1, 21), default=5)
    p.add_argument("--scenes", type=int, choices=range(4), default=0)
    p.add_argument("--evidence", action="store_true")
    p.add_argument(
        "--models", type=Path, default=ROOT / "models" if (ROOT / "models").exists() else None
    )
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--run",
        type=Path,
        default=(
            RESULTS / "kaggle-v3" if (RESULTS / "kaggle-v3/cache").is_dir() else RESULTS / "rebuild"
        ),
    )
    args = p.parse_args()
    engine = MovieSearch(args.models, args.run, args.device, rerank=args.scenes > 0)
    while True:
        try:
            text = (
                args.query
                if args.query is not None
                else input("Описание фильма (Enter для выхода) > ")
            )
            if not text.strip() and args.query is None:
                break
            for r in engine.search(text, k=args.k, scenes=args.scenes):
                print(f"{r['rank']}. {r['title']} ({r['year']})")
                if args.evidence:
                    print(r["scene"], "\n")
        except (KeyboardInterrupt, EOFError):
            break
        except ValueError as error:
            if args.query is not None:
                p.error(str(error))
            print(error)
        if args.query is not None:
            break


if __name__ == "__main__":
    main()
