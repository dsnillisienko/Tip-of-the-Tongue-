import argparse
import json
import shutil
import sys
from pathlib import Path
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.corpus import ROOT, sha256

MANIFEST = ROOT / "configs/models.json"


def prepare(destination, archive=None):
    manifest = json.loads(MANIFEST.read_text())
    if archive and sha256(archive) != manifest["archive_sha256"]:
        raise ValueError("Контрольная сумма search.moviepack не совпала")
    for model, meta in manifest["models"].items():
        for name, checksum in meta["sha256"].items():
            path = destination / model / name
            if path.is_file() and sha256(path) == checksum:
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".part")
            if archive:
                with ZipFile(archive) as z, z.open(f"models/{model}/{name}") as inp, tmp.open(
                    "wb"
                ) as out:
                    shutil.copyfileobj(inp, out)
            else:
                from huggingface_hub import hf_hub_download

                revision = (
                    meta.get("weights_revision", meta["revision"])
                    if name == "model.safetensors"
                    else meta["revision"]
                )
                cached = hf_hub_download(repo_id=meta["repo"], revision=revision, filename=name)
                shutil.copyfile(cached, tmp)
            if sha256(tmp) != checksum:
                raise ValueError(f"Проверь версию {model}/{name}")
            tmp.replace(path)
        print(meta["repo"], "OK", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--archive", type=Path)
    p.add_argument("--destination", type=Path, default=ROOT / "models")
    a = p.parse_args()
    prepare(a.destination, a.archive)
