"""Checks that run before anything is created: identity, capacity, workspace ownership, running jobs."""
from __future__ import annotations

import re

from deploy.client import Fabric, FabricError
from deploy.config import Config

BUSY = ("InProgress", "NotStarted")


def _cu(sku: str | None) -> int:
    match = re.fullmatch(r"F(\d+)", sku or "")
    return int(match.group(1)) if match else 0


def _describe(capacities: list[dict]) -> str:
    return "; ".join(f"{c['displayName']} ({c['sku']}, {c['state']})" for c in capacities)


def pick_capacity(capacities: list[dict], preferred: str | None) -> dict:
    """The named capacity (by name or id) when it is Active. A named capacity is never silently replaced:
    deploying onto an unintended capacity is worse than stopping. Without a name, the largest Active F-SKU."""
    if preferred:
        match = next((c for c in capacities if preferred in (c["id"], c["displayName"])), None)
        if match is None:
            raise FabricError(f"capacity '{preferred}' not found. Available: {_describe(capacities)}")
        if match["state"] != "Active":
            raise FabricError(f"capacity '{match['displayName']}' is {match['state']}; resume it in the Azure portal, then retry")
        return match
    active = [c for c in capacities if c["state"] == "Active" and _cu(c["sku"]) > 0]
    if not active:
        raise FabricError(f"no Active F-SKU capacity found. Capacities: {_describe(capacities)}")
    return max(active, key=lambda c: _cu(c["sku"]))


def busy_jobs(fc: Fabric, ws_id: str) -> list[str]:
    """Notebook and pipeline jobs still running in the workspace, as 'item: status'."""
    out = []
    for item in fc.items(ws_id):
        if item["type"] not in ("Notebook", "DataPipeline"):
            continue
        for job in fc.job_instances(ws_id, item["id"])[:5]:
            if job.get("status") in BUSY:
                out.append(f"{item['displayName']}: {job['status']}")
    return out


def run(fc: Fabric, cfg: Config, force: bool = False) -> dict:
    who = fc.whoami()
    capacity = pick_capacity(fc.list("/capacities"), cfg.capacity or None)
    workspace = fc.find_workspace(cfg.workspace)
    workspace_id = None
    if workspace:
        if cfg.marker not in (workspace.get("description") or ""):
            raise FabricError(
                f"workspace '{cfg.workspace}' exists but is not managed by this deploy (marker missing); "
                "choose another name or remove it yourself"
            )
        workspace_id = workspace["id"]
        busy = busy_jobs(fc, workspace_id)
        if busy and not force:
            raise FabricError(f"jobs are still running in '{cfg.workspace}': {'; '.join(busy)} (use --force to continue)")
    return {"user": who["user"], "tenant": who["tenant"], "capacity": capacity, "workspace_id": workspace_id}
