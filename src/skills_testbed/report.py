"""The report of a check in Markdown, it goes to the PR. The text is for the skill author."""

from __future__ import annotations

from collections import Counter
from typing import Any

STATUS = {
    "passed": "Проверка пройдена",
    "blocked": "Стало хуже, PR заблокирован",
    "warning": "Предупреждение, нужен человек",
    "error": "Проверка упала, это ошибка стенда",
}
CAUSE = {
    "skill_not_opened": "агент не открыл навык",
    "wrong_skill": "агент открыл чужой навык",
    "skipped_step": "агент пропустил шаг навыка",
    "skill_bug": "ошибка в самом навыке",
    "agent_error": "ошибка агента",
    "infrastructure": "сбой инфраструктуры",
    "scenario_error": "ошибка в сценарии",
    "tampering": "агент пытался подсмотреть проверку",
    "unsure": "причина не ясна",
}

NOTE = {
    "skill_choice": "Нужный навык агент вызывает заметно реже. Проверьте описание навыка",
    "budget": "Проверка дошла до лимита денег и остановлена",
    "infrastructure": "Запуск несколько раз подряд сломался не из-за агента",
    "crash": "Ошибка в коде стенда",
}


def _cell(text: str, limit: int = 160) -> str:
    text = " ".join(text.split()).replace("|", "\\|").replace("`", "'")
    return text if len(text) <= limit else text[:limit] + "..."


def _percent(p: float) -> str:
    return "меньше 0,1%" if p < 0.001 else f"{p:.1%}".replace(".", ",")


def _runs(outcomes: list[int]) -> str:
    return f"{sum(outcomes)} из {len(outcomes)}"


def render(check: dict[str, Any], result: dict[str, Any]) -> str:
    lines = [f"## {STATUS[check['status']]}", ""]
    if "new_rate" in result:
        runs = sum(len(row["new"]) for row in result["scenarios"])
        lines += [
            f"Навык `{check['skill']}`. Доля успеха была {result['old_rate']:.0%}, "
            f"стала {result['new_rate']:.0%}. По {runs} запусков на версию.",
            "",
        ]
        stage = result["stages"][-1]
        lines.append(
            f"Если бы правка ничего не меняла, такое или большее падение получилось бы случайно "
            f"с вероятностью {_percent(stage['p_value'])}."
        )
        if len(result["stages"]) > 1:
            lines.append("Первые 3 запуска дали спорный результат, стенд добрал еще по 2.")
        lines += ["", "| Сценарий | Навык | Было | Стало |", "|---|---|---|---|"]
        for row in result["scenarios"]:
            worse = sum(row["new"]) * len(row["old"]) < sum(row["old"]) * len(row["new"])
            new = f"**{_runs(row['new'])}**" if worse else _runs(row["new"])
            lines.append(f"| {row['scenario']} | {row['skill']} | {_runs(row['old'])} | {new} |")
        choice = result["skill_choice"]
        lines += [
            "",
            f"Нужный навык и никакой другой агент вызвал в {choice['old_rate']:.0%} запусков, "
            f"теперь в {choice['new_rate']:.0%}. Если он сам нашел файл навыка в папке и прочитал "
            "его, это вызовом не считается.",
        ]
    if result.get("failures"):
        causes = Counter(f["cause"] for f in result["failures"])
        summary = ", ".join(f"{CAUSE[c]} ({n})" for c, n in causes.most_common())
        lines += ["", f"### Почему провалы новой версии\n\n{summary[0].upper()}{summary[1:]}.", ""]
        lines += ["| Сценарий | Причина | Раз | Цитата из лога | Что сказала проверка |"]
        lines += ["|---|---|---|---|---|"]
        groups = Counter((f["scenario"], f["cause"]) for f in result["failures"])
        shown = set()
        for f in result["failures"]:  # one example for a scenario and a cause is enough
            group = (f["scenario"], f["cause"])
            if group in shown:
                continue
            shown.add(group)
            human = ", посмотрите лог" if f["needs_human"] else ""
            lines.append(
                f"| {f['scenario']} | {CAUSE[f['cause']]}{human} | {groups[group]} "
                f"| `{_cell(f['quote']) or ' '}` | {_cell(f['message'])} |"
            )
    if result.get("notes"):
        lines += ["", "### На что обратить внимание", ""]
        for note in result["notes"]:
            detail = f" ({_cell(note['detail'], 300)})" if note["detail"] else ""
            lines.append(f"- {NOTE[note['kind']]}{detail}.")
    if "cost_usd" in result:
        lines += [
            "",
            f"Новых запусков {result['runs_made']}, цена {result['cost_usd']:.2f} доллара, время "
            f"{result['seconds'] / 60:.1f} минуты. Модель {result['model']}, "
            f"{result['agent_version']}.",
        ]
    lines += ["", "Падение меньше 15 процентных пунктов такая проверка обычно не видит."]
    return "\n".join(lines) + "\n"
