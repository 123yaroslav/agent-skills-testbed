# Стенд для тестирования навыков LLM-агентов

[![CI](https://github.com/123yaroslav/agent-skills-testbed/actions/workflows/ci.yml/badge.svg)](https://github.com/123yaroslav/agent-skills-testbed/actions/workflows/ci.yml)

Стенд прогоняет агента на задачах с документами и данными с навыком (Agent Skill) и без него. Он показывает, помогает ли навык, берет ли агент нужный навык из библиотеки, почему прогон провалился и не стало ли хуже после обновления. Навыки сейчас почти не тестируют, а их эффект зависит от модели и бывает отрицательным.

Готовы [дизайн-документ](docs/ml_system_design_doc.md), [EDA](notebooks/eda.ipynb) на открытых данных SkillsBench, [бейзлайн и MVP](notebooks/models.ipynb) двух моделей и сам сервис. Он принимает правку навыка, прогоняет агента на 12 сценариях и отвечает, стало ли хуже и почему. Проект курса ML System Design, ИТМО, 2026.

## Сервис

Нужен Docker и [uv](https://docs.astral.sh/uv/). Ключ и агент не нужны, по умолчанию сервис повторяет запуски, записанные на настоящем Claude Code.

```bash
docker compose up --build --detach --wait
uv run skills-testbed check --skill reconcile-exports --old skills --new examples/neutral-wording  # пройдет
uv run skills-testbed check --skill reconcile-exports --old skills --new examples/broken-border    # блокировка
```

Без Docker то же самое делает `uv run skills-testbed serve`. Описание API открывается на http://127.0.0.1:8000/docs, а тест «стало хуже» можно дернуть одной командой.

```bash
curl -s http://127.0.0.1:8000/v1/compare -H 'Content-Type: application/json' \
  -d '{"old": [[1,1,1],[1,1,1],[1,1,1]], "new": [[0,0,0],[0,1,0],[1,1,1]]}'
```

Чтобы проверить свою правку, нужен Claude Code со входом в аккаунт или с ключом `ANTHROPIC_API_KEY`. Положите новую версию в `my/reconcile-exports/SKILL.md` и запустите сервис с настоящим агентом. Проверка стоит от 0,2 до 0,5 доллара.

```bash
TESTBED_RUNNER=claude uv run skills-testbed serve
uv run skills-testbed check --skill reconcile-exports --old skills --new my
```

На каждый PR с правкой в `skills/` то же самое запускает [GitHub Actions](.github/workflows/skill-check.yml). Настройки сервиса это переменные `TESTBED_*` из [`settings.py`](src/skills_testbed/settings.py).

## Разработка

Нужны Python 3.12 и [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pre-commit install
uv run pre-commit run --all-files       # ruff, mypy, gitleaks
uv run pytest
uv run python -m skills_testbed.power   # таблица чувствительности
```

EDA пересобирается так. Скрипты скачивают данные по зафиксированным версиям, подробности в [data/README.md](data/README.md).

```bash
uv sync --group eda
uv run python scripts/fetch_eda_data.py
uv run python scripts/build_eda_tables.py
uv run --group eda jupyter nbconvert --to notebook --execute --inplace notebooks/eda.ipynb
```

Бейзлайн и MVP пересобираются так. Классификатору нужен вход в Claude Code, но ответы модели уже лежат в кэше, поэтому повторный запуск ничего не стоит.

```bash
uv run python scripts/evaluate_regression.py
uv run python scripts/classify_failures.py --split tune
uv run python scripts/classify_failures.py --split test
uv run --group eda jupyter nbconvert --to notebook --execute --inplace notebooks/models.ipynb
```

Запуски на настоящем агенте и нагрузочные тесты повторяются так. Первая часть стоит около 3,4 доллара.

```bash
export TESTBED_RUNNER=claude TESTBED_DB=runs/real.db
uv run python scripts/run_experiment.py select    # отбор сценариев
uv run skills-testbed serve                       # в другом терминале с теми же переменными
uv run python scripts/run_experiment.py checks    # все версии из examples/
uv run python scripts/classify_stand_failures.py  # причины провалов с правкой и без нее
uv run python scripts/run_experiment.py export
uv run python loadtest/api.py                     # нужны Docker и k6
uv run python loadtest/pr_flow.py
uv run --group eda python loadtest/plot.py
```

Линтер и форматер ruff, типы проверяет mypy в строгом режиме, ключи API ловит gitleaks. Все это запускают pre-commit перед коммитом и CI на каждый PR.

| Путь | Что там |
|---|---|
| `docs/` | Дизайн-документ, схемы и графики |
| `skills/` | Библиотека навыков, пока два |
| `examples/` | 10 правок этих навыков, 4 нейтральные и 6 сломанных |
| `notebooks/eda.ipynb` | EDA с графиками и выводами |
| `notebooks/models.ipynb` | Бейзлайн и MVP, подбор порогов и оценка на отложенных задачах |
| `data/processed/` | Таблицы для EDA и оценки моделей, кэш ответов LLM |
| `src/skills_testbed/` | Код стенда. API, воркер, запуск агента, сценарии, тест «стало хуже», классификатор причин |
| `scripts/` | Загрузка данных, оценка моделей, эксперимент на настоящем агенте |
| `loadtest/` | Нагрузочные тесты API и очереди |
| `tests/` | Тесты |

Правила веток и PR в [CONTRIBUTING.md](CONTRIBUTING.md).

Автор Ярослав Рогоза ([123yaroslav](https://github.com/123yaroslav)). Ревьюеры ДЗ Анна Шумилова ([ann04ka](https://github.com/ann04ka)) и Иван Александров ([Ivanich-spb](https://github.com/Ivanich-spb)). Лицензия [MIT](LICENSE).
