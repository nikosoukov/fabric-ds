from pathlib import Path

import pytest

from tools.nbbuild import contract_violations, parse_percent

ROOT = Path(__file__).resolve().parents[1]
SOURCES = sorted([*(ROOT / "notebooks").glob("*.py"), *(ROOT / "ops").glob("*.py")])


@pytest.mark.parametrize("path", SOURCES, ids=[p.stem for p in SOURCES])
def test_notebook_meets_cell_contract(path):
    cells = parse_percent(path.read_text(encoding="utf-8"))
    assert contract_violations(cells, path.stem) == []


@pytest.mark.parametrize("path", SOURCES, ids=[p.stem for p in SOURCES])
def test_every_code_cell_compiles(path):
    for index, cell in enumerate(parse_percent(path.read_text(encoding="utf-8"))):
        if cell.kind == "code":
            compile(cell.source, f"{path.name}[cell {index}]", "exec")
