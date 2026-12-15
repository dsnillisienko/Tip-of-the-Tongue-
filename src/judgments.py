def parse_export(state, rows):
    if (
        not isinstance(state, dict)
        or state.get("version") != 1
        or not isinstance(state.get("answers"), dict)
    ):
        raise ValueError("Нужен JSON версии 1 из формы разметки")
    by_id = {r["qid"]: r for r in rows}
    complete, excluded, partial = {}, [], []
    for qid, answer in state["answers"].items():
        if qid not in by_id or not isinstance(answer, dict):
            raise ValueError(f"Неизвестный запрос или формат {qid}")
        row = by_id[qid]
        status = answer.get("status")
        if status not in ("yes", "no", "pending"):
            raise ValueError(f"{qid}: неизвестный статус")
        grades = answer.get("grades")
        if not isinstance(grades, dict) or not set(grades) <= set(row["pool"]):
            raise ValueError(f"{qid}: фильм за пределами исходного пула")
        for movie, g in grades.items():
            if type(g) is not int or g not in (0, 1, 2):
                raise ValueError(f"{qid}: недопустимая оценка")
            if (movie == row["candidate_id"]) != (g == 2):
                raise ValueError(f"{qid}: только искомый фильм получает 2")
        if status != "yes" and row["candidate_id"] in grades:
            raise ValueError(f"{qid}: неподтверждённая цель")
        if row["split"] != "test":
            continue
        if status == "no":
            if not str(answer.get("note", "")).strip():
                raise ValueError(f"{qid}: укажи причину исключения")
            excluded.append(qid)
        elif status == "yes" and set(grades) == set(row["pool"]):
            complete[qid] = {int(i): g for i, g in grades.items()}
        elif status == "yes" or grades:
            partial.append(qid)
    return complete, sorted(excluded), sorted(partial)


def select_test(state, rows, count):
    complete, excluded, partial = parse_export(state, rows)
    if count not in (20, 30):
        raise ValueError("Зафиксируй объём test до оценки: 20 или 30")
    chosen = [r["qid"] for r in rows if r["split"] == "test" and r["qid"] not in excluded][:count]
    missing = [qid for qid in chosen if qid not in complete]
    if len(chosen) < count or missing:
        raise ValueError(
            f"CP2 не завершён. Полных test: {len(complete)}, "
            f"частичных: {len(partial)}, исключено: {len(excluded)}. "
            f"Нужны {count} по порядку. Проверь: {', '.join(missing) or 'резерв исчерпан'}."
        )
    return {qid: complete[qid] for qid in chosen}
