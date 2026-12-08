"""Return the demo to zero: delete the ML items and the demo tables. Notebooks, lakehouses and pipelines stay."""
from __future__ import annotations

from deploy.client import Fabric
from deploy.config import Config


def run(fc: Fabric, cfg: Config, st: dict) -> None:
    ws, lh = st["ws"], st["lh_ds"]
    for item_type in ("MLExperiment", "MLModel"):
        for item in fc.items(ws, item_type):
            fc.delete_item(ws, item["id"])
            print(f"deleted {item_type} {item['displayName']}")
    for entry in fc.onelake_list(ws, lh, "Tables/ds"):
        if str(entry.get("isDirectory")).lower() == "true":
            table = entry["name"].rstrip("/").rsplit("/", 1)[-1]
            fc.onelake_delete(ws, lh, f"Tables/ds/{table}")
            print(f"deleted table ds.{table}")
    fc.onelake_delete(ws, lh, "Files/verify/latest.json")
