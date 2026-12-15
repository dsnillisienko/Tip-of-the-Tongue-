import argparse
import sys
from pathlib import Path
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.corpus import ROOT, read_json, sha256
from src.retrieval import ENCODER, RERANKER
from src.splade import CONFIG, WEIGHTS

NOTICE = """Private non-commercial course project. Tip of the Tongue.
CMU Movie Summary Corpus, Bamman, O'Connor & Smith (2013).
https://www.cs.cmu.edu/~ark/personas/ . English Wikipedia plots, CC BY-SA.
Original article URLs: https://en.wikipedia.org/?curid=<movie_id>.
Derived indices: English stemming, MiniLM passage vectors and SPLADE weights.
https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2
https://huggingface.co/naver/splade-cocondenser-ensembledistil
SPLADE: CC BY-NC-SA 4.0 https://creativecommons.org/licenses/by-nc-sa/4.0/
License information and available model cards are included under models/.
"""


def files(models):
    for name in [
        "__init__",
        "bm25",
        "corpus",
        "features",
        "neural_core",
        "neural_models",
        "retrieval",
        "splade",
    ]:
        yield ROOT / f"src/{name}.py", f"src/{name}.py"
    for name in [
        "raw/MovieSummaries.tar.gz",
        "index/titles.json",
        "index/lengths.json",
        "stems/offsets.json",
        "stems/postings.jsonl",
        "sparse/splade.npz",
    ]:
        yield ROOT / "data" / name, f"data/{name}"
    run = (
        ROOT / "results/kaggle-v3"
        if (ROOT / "results/kaggle-v3/cache").is_dir()
        else ROOT / "results/rebuild"
    )
    key = read_json(run / "environment.json")["cache_key"]
    folder = run / "cache" / key / "passages"
    for path in [run / "environment.json", run / "passage-map.npz", *sorted(folder.glob("*.npy"))]:
        yield path, Path("results/kaggle-v3") / path.relative_to(run)
        if path.suffix == ".npy":
            checksum = path.with_suffix(".sha256")
            if sha256(path) != checksum.read_text().strip():
                raise ValueError(path)
            yield checksum, Path("results/kaggle-v3") / checksum.relative_to(run)
    for name, path in [("encoder", ENCODER), ("reranker", RERANKER), ("splade", CONFIG)]:
        folder = models / name if models else path
        for item in [
            "config.json",
            "tokenizer_config.json",
            "tokenizer.json",
            "special_tokens_map.json",
            "vocab.txt",
            "model.safetensors",
            "README.md",
        ]:
            source = (
                WEIGHTS
                if (not models and name == "splade" and item == "model.safetensors")
                else folder / item
            )
            if name == "reranker" and item == "README.md" and not source.exists():
                source = ROOT / "docs/reranker.md"
            if not source.exists() and item == "README.md":
                continue
            yield source, f"models/{name}/{item}"
    yield ROOT / "docs/LICENSE-Apache-2.0.txt", "models/LICENSE-Apache-2.0.txt"


def pack(out, models):
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with ZipFile(tmp, "w") as z:
        z.writestr("NOTICE.txt", NOTICE)
        for src, dest in files(models):
            z.write(src, dest)
    tmp.replace(out)
    checksum = sha256(out)
    out.with_suffix(".sha256").write_text(f"{checksum}  {out.name}\n")
    print(checksum, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "search.moviepack")
    p.add_argument(
        "--models", type=Path, default=ROOT / "models" if (ROOT / "models").exists() else None
    )
    args = p.parse_args()
    pack(args.out, args.models)
