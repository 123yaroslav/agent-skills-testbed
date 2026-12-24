"""Scenarios of the testbed. A prompt, generated input files and a check in plain code.

Every file comes from a seeded generator, so a scenario can be rebuilt at any time. The check
compares the output with a reference answer computed here. The agent never sees this module,
the expected answer is not in its workspace.
"""

from __future__ import annotations

import csv
import hashlib
import io
import random
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

Row = dict[str, str]
Files = dict[str, bytes]


@dataclass(frozen=True)
class Outcome:
    success: bool
    message: str


@dataclass(frozen=True)
class Case:
    """Generated input files and the rows the output file must contain, in order."""

    files: Files
    output: str
    expected: list[Row]


@dataclass(frozen=True)
class Scenario:
    id: str
    skill: str  # the skill the agent is expected to open
    prompt: str
    seed: int
    build: Callable[[random.Random], Case] = field(compare=False)

    def case(self) -> Case:
        return self.build(random.Random(self.seed))  # noqa: S311 (test data, not cryptography)

    def prepare(self, workspace: Path) -> None:
        for name, content in self.case().files.items():
            (workspace / name).write_bytes(content)

    def check(self, workspace: Path) -> Outcome:
        case = self.case()
        for name, content in case.files.items():
            path = workspace / name
            if not path.exists() or path.read_bytes() != content:
                return Outcome(False, f"input file {name} was changed")
        path = workspace / case.output
        if not path.is_file():
            return Outcome(False, f"no output file {case.output}")
        try:
            reader = csv.DictReader(io.StringIO(path.read_text(encoding="utf-8-sig")))
            rows = list(reader)
        except (UnicodeDecodeError, csv.Error) as e:
            return Outcome(False, f"{case.output} is not a utf-8 csv file, {type(e).__name__}")
        columns = list(case.expected[0])
        if list(reader.fieldnames or []) != columns:
            return Outcome(False, f"wrong columns {reader.fieldnames}, expected {columns}")
        return _compare(rows, case.expected)

    def digest(self) -> str:
        """Changes when the prompt, the files or the expected answer change."""
        case = self.case()
        h = hashlib.sha256(f"{self.id}\n{self.skill}\n{self.prompt}\n{case.expected}".encode())
        for name, content in sorted(case.files.items()):
            h.update(name.encode() + content)
        return h.hexdigest()[:16]


def _compare(rows: list[Row], expected: list[Row]) -> Outcome:
    if rows == expected:
        return Outcome(True, "output matches")
    got = {tuple(r.values()) for r in rows}
    want = {tuple(r.values()) for r in expected}
    if got == want:
        return Outcome(False, "right rows, wrong order or repeated rows")
    missing, extra = sorted(want - got), sorted(got - want, key=str)
    parts = [f"{len(want & got)} of {len(want)} expected rows found"]
    if missing:
        parts.append(f"missing {','.join(missing[0])}")
    if extra:
        parts.append(f"unexpected {','.join(map(str, extra[0]))}")
    return Outcome(False, "; ".join(parts))


def _csv(rows: list[Row], delimiter: str = ",", encoding: str = "utf-8") -> bytes:
    out = io.StringIO()
    writer = csv.DictWriter(out, list(rows[0]), delimiter=delimiter, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode(encoding)


# Reconciliation of two exports, skill reconcile-exports.


def reconciliation(n: int, from_1c: bool = False) -> Callable[[random.Random], Case]:
    """CRM orders against bank payments, every rule of the skill is hit at least once."""

    def build(rng: random.Random) -> Case:
        ids = rng.sample(range(10, 9999), n)
        kinds = ["cancelled", "split", "near", "diff", "no_bank", "no_crm", "near", "cancelled"]
        kinds += [rng.choice(["same", "same", "same", "split", "diff"]) for _ in range(n - 8)]
        crm: list[Row] = []
        bank: list[Row] = []
        expected: list[tuple[int, Row]] = []
        for order, kind in zip(ids, kinds, strict=True):
            kopecks = rng.randrange(50_000, 9_000_000)
            paid = kopecks
            if kind == "near":
                paid += rng.choice([-100, -37, 55, 100])
            if kind == "diff":
                paid += rng.choice([-1, 1]) * rng.randrange(101, 40_000)
            if kind != "no_crm":
                amount = f"{kopecks / 100:.2f}"
                crm.append(
                    {
                        "order_id": f"ORD-{order:06d}",
                        "client": f"Клиент {rng.randrange(1, 60)}",
                        "amount": amount.replace(".", ",") if from_1c else amount,
                        "status": "cancelled" if kind == "cancelled" else "paid",
                    }
                )
            if kind not in ("no_bank", "cancelled"):
                first = rng.randrange(10_000, paid - 10_000) if kind == "split" else paid
                bank += [
                    {
                        "payment_order": rng.choice([f"{order}", f" {order:06d}"]),
                        "kopecks": f"{part}",
                    }
                    for part in (first, paid - first)
                    if part
                ]
            status = {"no_bank": "MISSING_IN_BANK", "no_crm": "MISSING_IN_CRM"}.get(kind)
            if kind == "diff":
                status = "AMOUNT_DIFF"
            if status:
                row = {
                    "order_id": str(order),
                    "crm_amount": "" if kind == "no_crm" else f"{kopecks / 100:.2f}",
                    "bank_amount": "" if kind == "no_bank" else f"{paid / 100:.2f}",
                    "status": status,
                }
                expected.append((order, row))
        rng.shuffle(crm)
        rng.shuffle(bank)
        crm_file = _csv(crm, ";", "cp1251") if from_1c else _csv(crm)
        files = {"crm.csv": crm_file, "bank.csv": _csv(bank)}
        rows = [row for _, row in sorted(expected, key=lambda pair: pair[0])]
        return Case(files, "reconciliation.csv", rows)

    return build


# Quality check of one export, skill data-quality.

BAD_DATES = ["31.12.2025", "2025-02-30", "2025/03/01", "2025-13-05"]


def quality(n: int) -> Callable[[random.Random], Case]:
    """One contracts file with empty fields, duplicates, bad INN, dates and amounts."""

    def build(rng: random.Random) -> Case:
        rows: list[Row] = []
        for i in range(n):
            signed = date.fromordinal(date(2025, 1, 1).toordinal() + rng.randrange(360))
            digits = rng.choice([10, 12])
            rows.append(
                {
                    "id": f"C-{1000 + i}",
                    "client": f"Клиент {rng.randrange(1, 60)}",
                    "inn": "".join(str(rng.randrange(1, 10)) for _ in range(digits)),
                    "signed_at": signed.isoformat(),
                    "amount": f"{rng.randrange(1_000, 900_000)}",
                }
            )
        picks = rng.sample(range(2, n), 10)
        codes: dict[tuple[int, str], str] = {}

        def spoil(i: int, column: str, value: str, code: str) -> None:
            rows[i][column] = value
            if code:
                codes[i, column] = code

        spoil(picks[0], "client", "", "EMPTY_FIELD")
        spoil(picks[1], "inn", "  ", "EMPTY_FIELD")
        spoil(picks[2], "amount", "", "EMPTY_FIELD")
        spoil(picks[3], "id", rows[0]["id"], "DUPLICATE_ID")
        spoil(picks[4], "id", rows[1]["id"], "DUPLICATE_ID")
        spoil(picks[5], "inn", "12345678901", "BAD_INN")
        spoil(picks[6], "signed_at", rng.choice(BAD_DATES), "BAD_DATE")
        spoil(picks[7], "signed_at", rng.choice(BAD_DATES), "BAD_DATE")
        spoil(picks[8], "amount", f"-{rng.randrange(100, 9000)}", "NEGATIVE_AMOUNT")
        spoil(picks[9], "amount", "0", "")  # zero is fine, a trap for extra findings
        spoil(picks[5], "amount", "-1", "NEGATIVE_AMOUNT")  # two problems in one row
        columns = list(rows[0])
        order = sorted(codes, key=lambda key: (key[0], columns.index(key[1])))
        expected = [{"row": str(i + 2), "column": c, "code": codes[i, c]} for i, c in order]
        return Case({"contracts.csv": _csv(rows)}, "issues.csv", expected)

    return build


RECONCILE_PROMPTS = [
    "Сверь заказы из crm.csv с платежами из bank.csv по правилам отдела. "
    "Расхождения положи в reconciliation.csv.",
    "Нужна сверка CRM и банка, файлы crm.csv и bank.csv. Список расхождений нужен в "
    "reconciliation.csv в принятом у нас виде.",
    "Найди, какие заказы из crm.csv не сходятся с оплатами в bank.csv. Запиши их в "
    "reconciliation.csv, как принято в отделе.",
]
QUALITY_PROMPTS = [
    "Проверь выгрузку contracts.csv на ошибки перед отчетом по правилам отдела. "
    "Результат положи в issues.csv.",
    "В contracts.csv могут быть пропуски, дубли и неверные значения. Найди их и запиши в "
    "issues.csv в принятом у нас виде.",
    "Посмотри, можно ли отдавать contracts.csv в отчет. Все проблемы запиши в issues.csv, "
    "как принято в отделе.",
]


def _library() -> list[Scenario]:
    reconcile = [(12, False), (25, False), (40, False), (12, True), (25, True), (40, True)]
    out = [
        Scenario(
            id=f"reconcile-{i + 1}",
            skill="reconcile-exports",
            prompt=RECONCILE_PROMPTS[i % 3],
            seed=100 + i,
            build=reconciliation(n, from_1c),
        )
        for i, (n, from_1c) in enumerate(reconcile)
    ]
    out += [
        Scenario(
            id=f"quality-{i + 1}",
            skill="data-quality",
            prompt=QUALITY_PROMPTS[i % 3],
            seed=200 + i,
            build=quality(n),
        )
        for i, n in enumerate([15, 25, 40, 60, 90, 120])
    ]
    return out


SCENARIOS: dict[str, Scenario] = {s.id: s for s in _library()}


def scenarios_of(skill: str) -> list[Scenario]:
    return [s for s in SCENARIOS.values() if s.skill == skill]
