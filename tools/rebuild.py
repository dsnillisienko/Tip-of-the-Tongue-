import argparse
import hashlib
import shutil
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nltk.stem.snowball import SnowballStemmer
from src.bm25 import build_index, tokenize
from src.corpus import DATA, INDEX, RESULTS, ROOT, plots, read_json, sha256, write_json
from src.neural_core import OVERLAP, SEED, WIDTH, WINDOW
from src.neural_models import Frozen, cached_array, digest, pack_plots
from src.retrieval import ENCODER, RERANKER
from src.splade import CONFIG, WEIGHTS


def build_stems():
    stem = lru_cache(None)(SnowballStemmer("english").stem)
    docs = ((i, " ".join(map(stem, tokenize(plot)))) for i, plot in plots())
    folder = DATA / "stems"
    build_index(docs, folder)
    if read_json(folder / "lengths.json") != read_json(INDEX / "lengths.json"):
        raise ValueError("Изменилась длина пересказов")
    print(len(read_json(folder / "offsets.json")), "основ")


def dense(ids, texts, encoder, out, device):
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    model = Frozen(encoder, device)
    tokens, windows, _, spans, starts = pack_plots(model.tok, texts, WINDOW, OVERLAP)
    info = dict(
        corpus=digest([hashlib.sha256(t.encode()).hexdigest() for t in texts]),
        encoder=sha256(encoder / "model.safetensors"),
        tokenizer=sha256(encoder / "tokenizer.json"),
        window=WINDOW,
        overlap=OVERLAP,
        device=device,
        seed=SEED,
        ids=digest(ids.tolist()),
        torch=str(torch.__version__),
        implementation=sha256(ROOT / "src/neural_models.py"),
    )
    key = digest(info)[:20]

    def encode(left, right):
        return model.run([(tokens[a:b],) for a, b in windows[left:right]])

    vectors = cached_array(out / "cache" / key, "passages", len(windows), WIDTH, encode)
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=2e-4):
        raise ValueError("Проверь нормировку MiniLM")
    np.savez_compressed(
        out / "passage-map.npz",
        film_ids=ids,
        starts=starts,
        char_offsets=spans,
        token_ranges=windows,
    )
    write_json(out / "environment.json", dict(info, cache_key=key))


def benchmark(folder, encoder, judgments):
    from tools.ivf_benchmark import run as measure_ivf

    test = read_json(judgments / "queries.json")
    model = Frozen(encoder, "cpu")
    ids = [
        model.tok.encode(text, add_special_tokens=False, verbose=False) for text in test.values()
    ]
    np.save(folder / "query_vectors.npy", model.run([(seq,) for seq in ids]))
    write_json(folder / "query_order.json", list(test))
    cp2 = folder / "cp2"
    cp2.mkdir(exist_ok=True)
    write_json(cp2 / "queries.json", list(test))
    shutil.copyfile(judgments / "qrels_cp2.tsv", cp2 / "qrels.tsv")
    measure_ivf(folder)


def run(a):
    def call(file, *args):
        subprocess.run([sys.executable, ROOT / file, *args], cwd=ROOT, check=True)

    models = [ENCODER, RERANKER, CONFIG]
    weights = WEIGHTS
    if a.models:
        models = [a.models / name for name in ("encoder", "reranker", "splade")]
        weights = models[2] / "model.safetensors"
    if not all((p / "tokenizer.json").exists() for p in models) or not weights.exists():
        raise FileNotFoundError(
            "Распакуй search.moviepack и укажи --models или подготовь снимки Hugging Face"
        )
    call("reproduce.py", "--judgments", a.judgments, "--count", "30")
    build_stems()
    call(
        "tools/build_splade.py",
        "--config",
        models[2],
        "--weights",
        weights,
        "--device",
        a.index_device,
    )
    ids = np.array(sorted(map(int, read_json(INDEX / "lengths.json"))))
    lookup = dict(plots())
    dense(ids, [lookup[i] for i in ids], models[0], a.out, a.index_device)
    extra = ["--models", a.models] if a.models else []
    dest = a.out / "selected"
    args = ["--run", a.out, "--out", dest, "--judgments", a.judgments, *extra]
    call("tools/selected.py", *args)
    if a.filled:
        call("tools/selected.py", *args, "--filled", a.filled)
    if a.judgments == (DATA / "judgments/decisions.json").resolve():
        call(
            "tools/final_table.py",
            "--rankings",
            dest / "rankings.npz",
            "--out",
            a.out / "final",
        )
    else:
        print("Собственный набор оценок. Таблица по сохранённому пулу пропущена.")
    benchmark(a.out, models[0], RESULTS / "cp2-30" / sha256(a.judgments)[:12])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--index-device", default="cpu", choices=["cpu", "cuda", "mps"])
    p.add_argument(
        "--models", type=Path, default=ROOT / "models" if (ROOT / "models").exists() else None
    )
    p.add_argument("--out", type=Path, default=RESULTS / "rebuild")
    p.add_argument("--judgments", type=Path, default=DATA / "judgments/decisions.json")
    p.add_argument("--filled", type=Path)
    a = p.parse_args()
    for name in ["out", "models", "judgments", "filled"]:
        path = getattr(a, name)
        if path is not None:
            setattr(a, name, path.resolve())
    run(a)
