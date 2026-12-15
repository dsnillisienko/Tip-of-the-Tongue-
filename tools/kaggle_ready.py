import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.judgments import select_test

TITLE = "Tip of the Tongue Search Lab 2026"
SLUG = "tip-of-the-tongue-search-lab-2026"
BASE = ROOT / "notebooks/02_neural_kaggle.ipynb"


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def with_export(nb, path, count):
    state = read(path)
    rows = [json.loads(s) for s in (ROOT / "data/queries/split.jsonl").read_text().splitlines()]
    if count is None:
        try:
            select_test(state, rows, 30)
            count = 30
        except ValueError:
            count = 20
    select_test(state, rows, count)
    stripped = {
        "version": 1,
        "answers": {
            q: {
                "grades": a["grades"],
                "status": a["status"],
                "note": "Excluded before evaluation" if a["status"] == "no" else "",
            }
            for q, a in state["answers"].items()
        },
    }
    cell = next(c for c in nb["cells"] if "tot-judgments" in c["metadata"].get("tags", []))
    cell["source"] = [
        "EMBEDDED_STATE = " + repr(stripped) + "\n",
        "REQUESTED_COUNT = " + str(count),
    ]
    return nb


def core(nb):
    return [
        (c["cell_type"], "".join(c["source"]))
        for c in nb["cells"]
        if "tot-judgments" not in c["metadata"].get("tags", [])
    ]


def save(nb, draft):
    owner = os.environ.get("KAGGLE_USERNAME", "").strip()
    dataset = os.environ.get("TOT_KAGGLE_DATASET", "").strip()
    if not owner or "/" in owner or dataset.count("/") != 1 or not all(dataset.split("/")):
        raise ValueError("Укажи KAGGLE_USERNAME и TOT_KAGGLE_DATASET в формате owner/slug.")

    from kagglehub.clients import build_kaggle_client
    from kagglesdk.kernels.types.kernels_api_service import (
        ApiSaveKernelRequest,
        ApiGetKernelRequest,
        KernelExecutionType,
    )

    get = ApiGetKernelRequest()
    get.user_name = owner
    get.kernel_slug = SLUG
    with build_kaggle_client() as client:
        api = client.kernels.kernels_api_client
        try:
            old = api.get_kernel(get)
        except Exception as e:
            code = getattr(getattr(e, "response", None), "status_code", None)
            if code == 403 and draft:
                from kagglesdk.kernels.types.kernels_api_service import (
                    ApiListKernelsRequest,
                    KernelsListViewType,
                )

                listing = ApiListKernelsRequest()
                listing.group = KernelsListViewType.PUBLIC_AND_USERS_PRIVATE
                listing.user = owner
                listing.search = TITLE
                listing.page_size = 100
                existing = api.list_kernels(listing)
                if existing.next_page_token or any(
                    k.ref == owner + "/" + SLUG for k in existing.kernels
                ):
                    raise
            elif code != 404:
                raise
            old = None
        if old:
            prior = core(json.loads(old.blob.source))
            initial_draft = (
                draft
                and hashlib.sha256(json.dumps(prior, ensure_ascii=False).encode()).hexdigest()
                == "b74fb18c3b258af64a051dbae60304771a8e4fbbc49fa5f2b9f54a5eb8b34ae4"
            )
            if not old.metadata.is_private or (prior != core(nb) and not initial_draft):
                raise ValueError(
                    "Удалённый ноутбук изменён. Сохрани локальную версию через --local-only и импортируй вручную."
                )
            if draft and any(
                "EMBEDDED_STATE = None" not in "".join(c["source"])
                for c in json.loads(old.blob.source)["cells"]
                if "tot-judgments" in c["metadata"].get("tags", [])
            ):
                raise ValueError("Разметка уже привязана, черновик не будет записан.")
        req = ApiSaveKernelRequest()
        req.slug = owner + "/" + SLUG
        req.new_title = TITLE
        if old:
            req.id = old.metadata.id
        req.text = json.dumps(nb, ensure_ascii=False)
        req.kernel_type = "notebook"
        req.language = "python"
        req.dataset_data_sources = [dataset]
        req.is_private = True
        req.enable_gpu = True
        req.machine_shape = "NvidiaTeslaT4"
        req.enable_internet = False
        req.kernel_execution_type = KernelExecutionType.QUICK_SAVE
        resp = api.save_kernel(req)
        if resp.error or resp.invalid_dataset_sources:
            raise RuntimeError((resp.error, resp.invalid_dataset_sources))
        got = api.get_kernel(get)
        body = json.loads(got.blob.source)
        assert (
            got.metadata.is_private and got.metadata.enable_gpu and not got.metadata.enable_internet
        ), got.metadata.to_dict()
        assert dataset in (
            got.metadata.dataset_data_sources or []
        ), got.metadata.dataset_data_sources
        assert [(c["cell_type"], "".join(c["source"])) for c in body["cells"]] == [
            (c["cell_type"], "".join(c["source"])) for c in nb["cells"]
        ]
        print(
            "Verified private quick-save:",
            got.metadata.ref,
            "GPU:",
            got.metadata.machine_shape,
            "dataset:",
            got.metadata.dataset_data_sources,
            "version:",
            got.metadata.current_version_number,
        )


def main():
    p = argparse.ArgumentParser(
        description="Собрать ноутбук с оценками. Загрузка только с --upload, без запуска GPU."
    )
    p.add_argument("export", nargs="?", type=Path)
    p.add_argument("--count", choices=[20, 30], type=int)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--local-only", action="store_true")
    mode.add_argument("--upload", action="store_true")
    p.add_argument("--draft", action="store_true")
    a = p.parse_args()
    nb = read(BASE)
    if not a.draft:
        export = a.export or ROOT / "data/judgments/decisions.json"
        if not export.is_file():
            p.error("Сначала скачай JSON из формы или передай путь явно.")
        nb = with_export(nb, export, a.count)
        dst = ROOT / "notebooks/02_neural_ready.ipynb"
        dst.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
        print("Validated", export, "→", dst, flush=True)
    elif a.export or a.count:
        p.error("--draft несовместим с экспортом/--count")
    if a.upload:
        save(nb, a.draft)


if __name__ == "__main__":
    main()
