"""The skill library. Load it, validate an edited skill, hash a version, pick a neighbour."""

from __future__ import annotations

import difflib
import hashlib
import math
import re
from collections import Counter
from collections.abc import Mapping
from pathlib import Path, PurePosixPath

Files = Mapping[str, str]  # path inside the skill folder -> text
Library = Mapping[str, Files]  # skill name -> its files

NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")
MAX_FILES = 50
MAX_BYTES = 512 * 1024


class InvalidSkillError(ValueError):
    """The uploaded skill cannot be installed."""


def load_skill(folder: Path) -> dict[str, str]:
    return {
        path.relative_to(folder).as_posix(): path.read_text(encoding="utf-8")
        for path in sorted(folder.rglob("*"))
        if path.is_file() and not path.name.startswith(".")
    }


def load_library(folder: Path) -> dict[str, dict[str, str]]:
    return {p.parent.name: load_skill(p.parent) for p in sorted(folder.glob("*/SKILL.md"))}


def validate(files: Files) -> None:
    """Uploaded paths are written to disk, so nothing may leave the skill folder."""
    if "SKILL.md" not in files:
        raise InvalidSkillError("SKILL.md is missing")
    if len(files) > MAX_FILES:
        raise InvalidSkillError(f"more than {MAX_FILES} files")
    if sum(len(text.encode()) for text in files.values()) > MAX_BYTES:
        raise InvalidSkillError(f"more than {MAX_BYTES // 1024} KB of files")
    for name in files:
        path = PurePosixPath(name)
        if path.is_absolute() or "\\" in name or "\0" in name or not path.parts:
            raise InvalidSkillError(f"bad path {name!r}")
        if any(part == ".." or part.startswith(".") for part in path.parts):
            raise InvalidSkillError(f"bad path {name!r}")
    if not description(files):
        raise InvalidSkillError("SKILL.md has no description in its header")


def description(files: Files) -> str:
    """The description line from the SKILL.md header, the agent picks a skill by this text."""
    header = re.match(r"---\n(.*?)\n---", files.get("SKILL.md", ""), re.DOTALL)
    if not header:
        return ""
    line = re.search(r"^description:\s*(.+)$", header.group(1), re.MULTILINE)
    return line.group(1).strip() if line else ""


def with_skill(library: Library, skill: str, files: Files) -> dict[str, Files]:
    """The same library with one skill replaced. Both versions of a check differ only there."""
    return {**library, skill: files}


def edit(old: Library, new: Library) -> str:
    """Unified diff of two libraries without context lines."""
    out: list[str] = []
    for skill in sorted(old.keys() | new.keys()):
        before, after = old.get(skill, {}), new.get(skill, {})
        for path in sorted(before.keys() | after.keys()):
            a, b = before.get(path, "").splitlines(), after.get(path, "").splitlines()
            name = f"{skill}/{path}"
            out += difflib.unified_diff(a, b, name, name, lineterm="", n=0)
    return "\n".join(out)


def library_hash(library: Library) -> str:
    h = hashlib.sha256()
    for skill in sorted(library):
        for path in sorted(library[skill]):
            h.update(f"{skill}\0{path}\0{library[skill][path]}\0".encode())
    return h.hexdigest()[:16]


def install(library: Library, folder: Path) -> None:
    for skill, files in library.items():
        for name, text in files.items():
            path = folder / skill / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")


def _words(text: str) -> list[str]:
    """Word stems, crude on purpose. Five letters are enough to join Russian word forms."""
    return [w[:5] for w in re.findall(r"\w+", text.lower()) if len(w) > 2]


def neighbour(library: Library, skill: str, candidates: set[str] | None = None) -> str | None:
    """The skill with the closest description, TF-IDF weights and cosine similarity."""
    others = [s for s in sorted(library) if s != skill and (candidates is None or s in candidates)]
    if not others:
        return None
    counts = {s: Counter(_words(description(library[s]))) for s in (skill, *others)}
    document_count = Counter(w for c in counts.values() for w in c)
    idf = {w: math.log((1 + len(counts)) / (1 + n)) + 1 for w, n in document_count.items()}

    def similarity(other: str) -> float:
        a, b = counts[skill], counts[other]
        dot = sum(a[w] * b[w] * idf[w] ** 2 for w in a)
        norm = math.prod(math.sqrt(sum((c[w] * idf[w]) ** 2 for w in c)) for c in (a, b))
        return dot / norm if norm else 0.0

    return max(others, key=similarity)
