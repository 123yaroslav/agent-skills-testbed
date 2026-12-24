from __future__ import annotations

from pathlib import Path

import pytest

from skills_testbed.library import (
    InvalidSkillError,
    description,
    edit,
    install,
    library_hash,
    load_library,
    neighbour,
    validate,
    with_skill,
)

SKILLS = Path(__file__).parents[1] / "skills"


def skill(text: str) -> dict[str, str]:
    return {"SKILL.md": f"---\nname: x\ndescription: {text}\n---\n\nbody"}


def test_load_and_install_give_the_same_library(tmp_path: Path) -> None:
    library = load_library(SKILLS)
    assert set(library) == {"reconcile-exports", "data-quality"}
    install(library, tmp_path)
    assert load_library(tmp_path) == library


def test_hash_changes_only_with_content() -> None:
    library = load_library(SKILLS)
    same = with_skill(library, "data-quality", dict(library["data-quality"]))
    assert library_hash(same) == library_hash(library)
    assert library_hash(with_skill(library, "data-quality", skill("y"))) != library_hash(library)


@pytest.mark.parametrize("path", ["../x", "/etc/passwd", "a/../../x", ".claude/settings.json", ""])
def test_paths_cannot_leave_the_skill_folder(path: str) -> None:
    with pytest.raises(InvalidSkillError):
        validate({**skill("fine"), path: "text"})


def test_skill_needs_a_description_and_a_size_limit() -> None:
    with pytest.raises(InvalidSkillError, match="description"):
        validate({"SKILL.md": "no header"})
    with pytest.raises(InvalidSkillError, match="KB"):
        validate({**skill("fine"), "big.txt": "x" * 600_000})
    validate({**skill("fine"), "scripts/run.py": "print()"})


def test_neighbour_is_the_closest_description() -> None:
    library = {
        "reconcile": skill("Сверка двух выгрузок из банка и CRM"),
        "quality": skill("Проверка выгрузки из CRM на ошибки"),
        "slides": skill("Презентация для совета директоров"),
    }
    assert neighbour(library, "reconcile") == "quality"
    assert neighbour(library, "reconcile", {"slides"}) == "slides"
    assert neighbour({"one": skill("x")}, "one") is None
    assert description(library["slides"]).startswith("Презентация")


def test_edit_shows_only_changed_lines() -> None:
    old = {"a": skill("one"), "b": skill("same")}
    text = edit(old, with_skill(old, "a", skill("two")))
    assert "-description: one" in text
    assert "+description: two" in text
    assert "same" not in text
    assert edit(old, old) == ""
