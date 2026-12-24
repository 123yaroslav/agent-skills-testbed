from __future__ import annotations

import csv
import io
from pathlib import Path

import pytest

from skills_testbed.scenarios import SCENARIOS, Row, Scenario, scenarios_of


def write(workspace: Path, scenario: Scenario, rows: list[Row]) -> None:
    out = io.StringIO()
    writer = csv.DictWriter(out, list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    (workspace / scenario.case().output).write_text(out.getvalue(), encoding="utf-8")


@pytest.mark.parametrize("scenario", SCENARIOS.values(), ids=lambda s: s.id)
def test_check_accepts_only_the_reference_answer(scenario: Scenario, tmp_path: Path) -> None:
    scenario.prepare(tmp_path)
    expected = scenario.case().expected
    assert scenario.check(tmp_path).message.startswith("no output file")
    write(tmp_path, scenario, expected)
    assert scenario.check(tmp_path).success
    write(tmp_path, scenario, expected[:-1])
    assert "missing" in scenario.check(tmp_path).message
    write(tmp_path, scenario, expected[::-1])
    assert "wrong order" in scenario.check(tmp_path).message


def test_changed_input_is_a_failure(tmp_path: Path) -> None:
    scenario = SCENARIOS["quality-1"]
    scenario.prepare(tmp_path)
    write(tmp_path, scenario, scenario.case().expected)
    (tmp_path / "contracts.csv").write_text("id\n1\n", encoding="utf-8")
    assert not scenario.check(tmp_path).success


def test_reconciliation_by_hand() -> None:
    """Recompute one case with a short independent solution."""
    case = SCENARIOS["reconcile-5"].case()
    crm: dict[int, int] = {}
    bank: dict[int, int] = {}
    for row in csv.DictReader(io.StringIO(case.files["crm.csv"].decode("cp1251")), delimiter=";"):
        if row["status"] != "cancelled":
            crm[int(row["order_id"][4:])] = round(float(row["amount"].replace(",", ".")) * 100)
    for row in csv.DictReader(io.StringIO(case.files["bank.csv"].decode())):
        order = int(row["payment_order"])
        bank[order] = bank.get(order, 0) + int(row["kopecks"])
    different = [
        str(i)
        for i in sorted(crm.keys() | bank.keys())
        if abs(crm.get(i, 0) - bank.get(i, 0)) > 100
    ]
    assert [row["order_id"] for row in case.expected] == different


def test_every_skill_has_six_scenarios() -> None:
    assert len(scenarios_of("reconcile-exports")) == len(scenarios_of("data-quality")) == 6
    assert scenarios_of("unknown") == []
