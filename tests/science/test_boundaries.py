"""The science package stays usable without the service: no Django, no database, no HTTP."""

import ast
from pathlib import Path

import pytest

SCIENCE = Path(__file__).resolve().parents[2] / "science"
FORBIDDEN = {"django", "ninja", "psycopg", "procrastinate", "thaman", "statsmodels", "linearmodels"}


def imports(source: str) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            found.add(node.module.split(".")[0])
    return found


@pytest.mark.parametrize("path", sorted(SCIENCE.rglob("*.py")), ids=lambda p: p.name)
def test_science_does_not_know_the_service(path: Path) -> None:
    assert not imports(path.read_text(encoding="utf-8")) & FORBIDDEN


def modules(source: str) -> set[str]:
    """Everything that is imported, with its full name: `from science import market` counts as science.market."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            found |= {node.module} | {f"{node.module}.{alias.name}" for alias in node.names}
    return found


MAY_NOT_KNOW = [
    path
    for part in ("learn", "decide")
    for path in sorted((SCIENCE / part).rglob("*.py"))
    if path.name
    != "grade.py"  # compares what was learned with the truth, and is asked by nobody but the truth page
]


@pytest.mark.parametrize("path", MAY_NOT_KNOW, ids=lambda p: p.name)
def test_who_learns_and_decides_does_not_see_the_market(path: Path) -> None:
    seen = {name for name in modules(path.read_text(encoding="utf-8")) if name.startswith("science.market")}
    assert not seen, "the shop may only know what is in its books"
