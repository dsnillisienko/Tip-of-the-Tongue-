import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(*args):
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description="Проверка результатов и пересборка поиска фильмов")
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda"))
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    if args.archive and not args.rebuild:
        parser.error("--archive используется с --rebuild")
    if args.rebuild:
        extra = ["--archive", args.archive.resolve()] if args.archive else []
        run("tools/prepare_models.py", *extra)
        run("tools/rebuild.py", "--index-device", args.device, "--models", ROOT / "models")
    else:
        run("tools/final_table.py")
        run("tools/compare_scenes.py")


if __name__ == "__main__":
    main()
