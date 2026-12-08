"""IDs of the items the deploy created, kept in a git-ignored file so later commands can find them."""
from __future__ import annotations

import json
from pathlib import Path

STATE_FILE = Path(__file__).resolve().parent / ".state.json"


def load_state(path: Path = STATE_FILE) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save_state(state: dict, path: Path = STATE_FILE) -> None:
    path.write_text(json.dumps(state, indent=2), encoding="utf-8")
