"""IDs of the items the deploy created, kept in a git-ignored file so later commands can find them."""
from __future__ import annotations

import json
from pathlib import Path

from deploy.client import Fabric, FabricError
from deploy.config import Config

STATE_FILE = Path(__file__).resolve().parent / ".state.json"


def load_state(path: Path = STATE_FILE) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save_state(state: dict, path: Path = STATE_FILE) -> None:
    path.write_text(json.dumps(state, indent=2), encoding="utf-8")


def refresh_state(fc: Fabric, cfg: Config, st: dict) -> dict:
    """Rebuild the ID map from the live workspace, so commands work even without the state file."""
    workspace = fc.find_workspace(cfg.workspace)
    if not workspace:
        raise FabricError(f"workspace '{cfg.workspace}' not found; run `python -m deploy up` first")
    st["ws"] = workspace["id"]
    st["nb"], st["pl"] = {}, {}
    for item in fc.items(workspace["id"]):
        name, kind = item["displayName"], item["type"]
        if kind == "Lakehouse":
            st[name] = item["id"]
        elif kind == "Environment":
            st["env"] = item["id"]
        elif kind == "Notebook":
            st["nb"][name] = item["id"]
        elif kind == "DataPipeline":
            st["pl"][name] = item["id"]
    return st
