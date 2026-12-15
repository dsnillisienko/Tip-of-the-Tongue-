import base64, io, json, textwrap, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHA = "e497fb1eb4501baebbc086cc961c3cb425bb20c510a835c6af5056e89f3d9b99"


def build():
    cells = []

    def add(kind, source, tag=None):
        s = textwrap.dedent(source).strip()
        cell = dict(
            cell_type=kind,
            id=f"cell-{len(cells)+1:02}",
            metadata={"tags": [tag]} if tag else {},
            source=s.splitlines(True),
        )
        if kind == "code":
            cell.update(outputs=[], execution_count=None)
        cells.append(cell)

    add(
        "markdown",
        """# Поиск фильма по описанию

## Данные

В этом прогоне сравниваю BM25, MiniLM и cross-encoder из Лабы 2. Проверяю, что будет, если вместо начала сюжета брать самый похожий на запрос фрагмент. Это первый эксперимент, до SPLADE.

К ноутбуку подключаю приватный датасет с архивом tot-assets-v1.totbundle. В версии ready уже есть 466 оценок из исходного пула. Разметку делегировал ИИ. Для шаблона нужен файл decisions.json.""",
    )
    add("code", "EMBEDDED_STATE = None\nREQUESTED_COUNT = None", "tot-judgments")
    add(
        "code",
        """
    import os, sys, json, base64, io, zipfile
    from pathlib import Path
    mounted = Path(os.environ.get('TOT_INPUT','/kaggle/input'))
    scratch = Path(os.environ.get('TOT_TEMP','/kaggle/temp/tot-search'))
    out = Path(os.environ.get('TOT_OUTPUT','/kaggle/working/tot-results'))
    state = EMBEDDED_STATE
    if state is None:
        explicit = os.environ.get('TOT_JUDGMENTS')
        exports = [Path(explicit)] if explicit else sorted({p for pat in ('movie-judgments*.json','decisions.json') for p in mounted.rglob(pat)})
        if len(exports) != 1:
            raise ValueError(f'Нужен один JSON из формы. Найдено: {len(exports)}. Выполни tools/kaggle_ready.py после экспорта или прикрепи один JSON как Input. Модели ещё не загружались.')
        state = json.loads(exports[0].read_text())
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    scratch.mkdir(parents=True,exist_ok=True)
    out.mkdir(parents=True,exist_ok=True)
    """,
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for n in (
            "__init__",
            "judgments",
            "metrics",
            "bm25",
            "corpus",
            "neural_controls",
            "neural_core",
            "neural_models",
            "neural_pipeline",
        ):
            p = "src/" + n + ".py"
            z.writestr(
                zipfile.ZipInfo(p), (ROOT / p).read_bytes(), compress_type=zipfile.ZIP_DEFLATED
            )
    add(
        "markdown",
        "## Корпус и модели\n\nКод из src упакован в ячейку. Сверяю SHA-256 архива с корпусом и весами, чтобы при повторе взять те же данные.",
    )
    add(
        "code",
        f"""
    code_root = scratch/'code'
    with zipfile.ZipFile(io.BytesIO(base64.b64decode('{base64.b64encode(buf.getvalue()).decode()}'))) as archive:
        archive.extractall(code_root)
    sys.path.insert(0,str(code_root))
    from src.neural_pipeline import unpack, cp2, read_films, run_models
    import numpy as np
    bundles = [Path(os.environ['TOT_ASSET_BUNDLE'])] if 'TOT_ASSET_BUNDLE' in os.environ else list(mounted.rglob('tot-assets-v1.totbundle'))
    if len(bundles)!=1: raise ValueError('Подключи один архив tot-assets-v1.totbundle как Input.')
    assets = unpack(bundles[0],scratch/'assets','{SHA}')
    """,
    )
    add(
        "markdown",
        "## BM25\n\nB0 оставляет все слова, B1 убирает стоп-слова. Параметры из Лабы 1. Читаю полные ранжирования и считаю метрики на исходном пуле.",
    )
    add(
        "code",
        """
    ids,texts,lexical,grades,rows=cp2(assets,state,out,REQUESTED_COUNT)
    """,
    )
    add(
        "markdown",
        """## Нейронный поиск

Беру окна по 192 токена с пересечением 48. У фильма несколько окон, а в выдачу он должен попасть один раз. Сравниваю начало, средний вектор и максимум косинуса. RRF объединяет BM25 и максимум по окнам.

CE получает запрос и лучшее окно. Считаю логиты для 100 фильмов один раз, дальше меняю глубину от 10 до 100. Отдельно проверяю удаление сомнительных деталей и 10 искусственных примеров с верной, ошибочной и пропущенной подсказкой. В Test их не включаю.""",
    )
    add(
        "code",
        """
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Для полного корпуса включи GPU в Kaggle Session options. CP2 уже сохранён.')
    corpus_ids,plots,names=read_films(assets/'data/raw/MovieSummaries.tar.gz')
    if not np.array_equal(ids,corpus_ids): raise ValueError('Различаются ID в корпусе и индексе BM25.')
    candidates=[p.parent for p in mounted.rglob('environment.json') if (p.parent/'cache').is_dir()]
    restore=os.environ.get('TOT_RESTORE') or (str(candidates[0]) if len(candidates)==1 else None)
    from src.neural_controls import controls, score_controls
    cq,cl,targets=controls(ids,plots,json.loads((assets/'configs/baseline.json').read_text()))
    texts.update(cq);lexical.update(cl)
    scores=run_models(assets,out,ids,plots,names,texts,lexical,grades,rows,'cuda',restore=restore)
    score_controls(out,targets)
    """,
    )
    add(
        "markdown",
        "## Результаты\n\nДля Hit@10 достаточно знать искомый фильм. nDCG и MAP здесь предварительные. Пары, которых не было в исходной разметке, лежат в pool_extension.csv. Пока у них нет оценок, nDCG и MAP предварительные.",
    )
    add(
        "code",
        """
    import pandas as pd
    display(pd.DataFrame(scores)[['system','nDCG@10','MAP','target_MRR','Hit@10','judged_at_10']].round(4))
    print('Файлы для сохранения:',out)
    for p in sorted(out.iterdir()): print(p.name)
    """,
    )
    import black

    for cell in cells:
        if cell["cell_type"] == "code":
            formatted = black.format_str("".join(cell["source"]), mode=black.Mode(line_length=100))
            cell["source"] = formatted.splitlines(True)
    return dict(
        nbformat=4,
        nbformat_minor=5,
        metadata=dict(
            kernelspec=dict(name="python3", language="python", display_name="Python 3"),
            language_info=dict(name="python"),
        ),
        cells=cells,
    )


if __name__ == "__main__":
    (ROOT / "notebooks/02_neural_kaggle.ipynb").write_text(
        json.dumps(build(), ensure_ascii=False, indent=1)
    )
