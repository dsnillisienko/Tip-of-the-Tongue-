import argparse
import os
import subprocess
import sys
from pathlib import Path


def main():
    tools = Path(__file__).resolve().parent
    p = argparse.ArgumentParser()
    p.add_argument("models", type=Path, help="Folder containing encoder and reranker")
    p.add_argument("--run", type=Path, default=tools.parent / "results/kaggle-v3")
    p.add_argument("--out", type=Path, default=tools.parent / "results/audit-reproduction")
    a = p.parse_args()
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        OMP_NUM_THREADS="2",
        TOKENIZERS_PARALLELISM="false",
    )

    def call(script, *args):
        subprocess.run([sys.executable, tools / script, *args], check=True, env=env)

    for mode in ("dev", "test", "proxy"):
        call("diagnose_search.py", mode, a.run, a.models, a.out / mode)
    call("diagnose_reranking.py", "dev", a.run, a.models, a.out / "dev")
    call("audit_summary.py", a.run, a.out)


if __name__ == "__main__":
    main()
