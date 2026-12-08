"""Delete the whole demo workspace, but only if this deploy created it."""
from __future__ import annotations

from deploy.client import Fabric, FabricError
from deploy.config import Config


def run(fc: Fabric, cfg: Config, yes: bool) -> None:
    workspace = fc.find_workspace(cfg.workspace)
    if not workspace:
        print(f"workspace '{cfg.workspace}' not found; nothing to delete")
        return
    if cfg.marker not in (workspace.get("description") or ""):
        raise FabricError(f"workspace '{cfg.workspace}' is not managed by this deploy (marker missing); refusing to delete it")
    if not yes:
        raise FabricError(f"down deletes workspace '{cfg.workspace}' and everything in it; pass --yes to confirm")
    fc.delete_workspace(workspace["id"])
    print(f"deleted workspace '{cfg.workspace}'")
