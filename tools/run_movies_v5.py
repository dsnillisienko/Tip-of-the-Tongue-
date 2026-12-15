import os
import subprocess
import sys
from pathlib import Path
from movie_signals import settings, WIKI_SHA, sha256


def run(a):
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        OPENBLAS_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
    )
    a.cache.mkdir(exist_ok=True, parents=True)
    if sha256(a.cache / "wiki.zip") != WIKI_SHA:
        raise ValueError("Unexpected Wikipedia Movie Plots archive")
    simple = ["--run", a.run, "--device", a.device]
    common = [
        *simple,
        "--models",
        a.models,
        "--audit",
        a.audit,
        "--v4",
        a.v4,
        "--cache",
        a.cache,
        "--out",
        a.out,
    ]

    def call(name, *extra, base=common):
        print("Running", name, *extra, flush=True)
        subprocess.run(
            [sys.executable, Path(__file__).with_name(name + ".py"), *base, *extra],
            check=True,
            env=env,
        )

    call("sparse_movies", "--out", a.cache / "sparse", base=simple)
    for tool in [
        "movie_signals",
        "movie_local",
        "movie_sparse_scores",
        "movie_alt_vectors",
        "movie_windows",
    ]:
        call(tool)
    for split in ["dev", "proxy"]:
        call("movie_compare", "--split", split)
    call("movie_compare", "--pick", a.pick, "--export")
    for method in a.pick.split(","):
        if method != "base":
            call("movie_windows", "--pool", method)
    call("movie_compare", "--pick", a.pick)
    call("movie_diagnostics")
    call("movie_report")


if __name__ == "__main__":
    p = settings()
    p.add_argument("--pick", default="triple-z,combined-triple")
    run(p.parse_args())
