"""Notebook toolchain: percent-format .py source -> cells -> Fabric .ipynb, plus the cell contract.

The contract keeps every demo notebook explainable on its own: a code-first bootstrap cell, the synthetic-data
banner, markdown before every code cell, presenter cues, a checkpoint cell and a closing recap.
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field

BANNER = "SYNTHETIC DATA · for training only · no OSFI or OCA data"
EXPERIMENT_CALL = re.compile(r"mlflow\.set_experiment\(\s*[\"']exp_ds_credit_risk[\"']\s*\)")
GUID = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
FORBIDDEN = ("%pip", "DefaultAzureCredential", "abfss://")
MARKER = re.compile(r"^# %%(.*)$")
MIN_MARKDOWN_WORDS = 350


@dataclass
class Cell:
    kind: str  # "code" or "markdown"
    source: str
    tags: list[str] = field(default_factory=list)


def parse_percent(text: str) -> list[Cell]:
    """Parse percent-format source. `# %%` starts a code cell, `# %% [markdown]` a markdown cell
    (its lines are prefixed `# `), and `tags=["a"]` after the marker sets cell tags."""
    cells: list[Cell] = []
    current: tuple[str, list[str], list[str]] | None = None
    for line in text.splitlines():
        match = MARKER.match(line)
        if match:
            if current:
                cells.append(_finish(*current))
            rest = match.group(1)
            tag_match = re.search(r"tags=(\[[^\]]*\])", rest)
            tags = list(ast.literal_eval(tag_match.group(1))) if tag_match else []
            current = ("markdown" if "[markdown]" in rest else "code", tags, [])
        elif current:
            current[2].append(line)
    if current:
        cells.append(_finish(*current))
    return cells


def _finish(kind: str, tags: list[str], lines: list[str]) -> Cell:
    if kind == "markdown":
        lines = [line[2:] if line.startswith("# ") else line[1:] if line.startswith("#") else line for line in lines]
    while lines and not lines[-1].strip():
        lines.pop()
    while lines and not lines[0].strip():
        lines.pop(0)
    return Cell(kind, "\n".join(lines), tags)


def to_ipynb(cells: list[Cell], *, lakehouse: dict | None = None, environment: dict | None = None) -> dict:
    """Build the Fabric Spark notebook JSON, with the default lakehouse and environment attached."""
    dependencies: dict = {}
    if lakehouse:
        dependencies["lakehouse"] = lakehouse
    if environment:
        dependencies["environment"] = environment
    metadata = {
        "kernel_info": {"name": "synapse_pyspark"},
        "kernelspec": {"name": "synapse_pyspark", "language": "Python", "display_name": "Synapse PySpark"},
        "language_info": {"name": "python"},
        "microsoft": {"language": "python", "language_group": "synapse_pyspark"},
        "dependencies": dependencies,
    }
    out = []
    for cell in cells:
        source = cell.source.splitlines(keepends=True)
        meta = {"tags": cell.tags} if cell.tags else {}
        if cell.kind == "markdown":
            out.append({"cell_type": "markdown", "metadata": meta, "source": source})
        else:
            out.append({"cell_type": "code", "metadata": meta, "source": source, "outputs": [], "execution_count": None})
    return {"nbformat": 4, "nbformat_minor": 4, "metadata": metadata, "cells": out}


def _category(name: str) -> str:
    if name.startswith("zz_"):
        return "ops"
    if re.match(r"nb_ds_0[1-5]_", name):
        return "live"
    return "prep"


def _has_heading(cells: list[Cell], phrase: str) -> bool:
    return any(
        c.kind == "markdown" and any(line.lstrip().startswith("#") and phrase in line for line in c.source.splitlines())
        for c in cells
    )


def contract_violations(cells: list[Cell], name: str) -> list[str]:
    """Return the cell-contract violations for a notebook (empty list = compliant)."""
    category = _category(name)
    found: list[str] = []
    code = [c for c in cells if c.kind == "code"]

    # rule 1: code-first bootstrap; experiment set before anything can log a run
    if not cells or cells[0].kind != "code":
        found.append("rule 1: the first cell must be a code cell")
    elif category != "ops" and any(re.search(r"^\s*(import mlflow|from mlflow)", c.source, re.M) for c in code):
        if not EXPERIMENT_CALL.search(cells[0].source):
            found.append('rule 1: the first cell must call mlflow.set_experiment("exp_ds_credit_risk")')

    # rule 2: banner
    if len(cells) < 2 or cells[1].kind != "markdown" or BANNER not in cells[1].source:
        found.append(f"rule 2: the second cell must be markdown containing the banner '{BANNER}'")

    # rule 3 and 5 and 9: live notebooks only
    if category == "live":
        for phrase in ("Where this fits", "The question", "Live path", "Going deeper (not run live)"):
            if not _has_heading(cells, phrase):
                found.append(f"rule 3: missing markdown heading '{phrase}'")
        if not any(c.kind == "markdown" and "Presenter cue" in c.source for c in cells):
            found.append("rule 5: at least one markdown cell must be a 'Presenter cue'")
        words = sum(len(c.source.split()) for c in cells if c.kind == "markdown")
        if words < MIN_MARKDOWN_WORDS:
            found.append(f"rule 9: only {words} markdown words, need at least {MIN_MARKDOWN_WORDS}")

    # rule 4: every code cell after the first is directly preceded by markdown
    for index, cell in enumerate(cells):
        if index > 0 and cell.kind == "code" and cells[index - 1].kind != "markdown":
            found.append(f"rule 4: code cell {index} is not preceded by a markdown cell")

    # rule 6: checkpoint
    if not any("checkpoint" in c.tags for c in code):
        found.append("rule 6: a code cell must be tagged 'checkpoint'")

    # rule 7: closing recap (not for ops notebooks)
    if category != "ops":
        last = cells[-1] if cells else None
        if not last or last.kind != "markdown" or "Best practice shown" not in last.source or "Next:" not in last.source:
            found.append("rule 7: the last cell must be markdown with 'Best practice shown' and 'Next:'")

    # rule 8: forbidden content
    for index, cell in enumerate(cells):
        if cell.kind != "code":
            continue
        for token in FORBIDDEN:
            if token in cell.source:
                found.append(f"rule 8: cell {index} contains forbidden '{token}'")
        if GUID.search(cell.source):
            found.append(f"rule 8: cell {index} contains a GUID")
    return found
