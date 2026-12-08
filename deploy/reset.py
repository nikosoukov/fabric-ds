"""Return the demo to zero: delete the ML items and the demo tables. Notebooks, lakehouses and pipelines stay.

Fabric soft-deletes ML experiments and models, and a deleted experiment name cannot be created again implicitly by
`mlflow.set_experiment` (PERMISSION_DENIED). So the ML items are purged permanently and then recreated empty through the API.
"""
from __future__ import annotations

from deploy import ml_items
from deploy.client import Fabric
from deploy.config import Config

ML_TYPES = ("MLExperiment", "MLModel")


def run(fc: Fabric, cfg: Config, st: dict) -> None:
    ws, lh = st["ws"], st["lh_ds"]
    for item_type in ML_TYPES:
        for item in fc.items(ws, item_type):
            fc.delete_item(ws, item["id"])
            print(f"deleted {item_type} {item['displayName']}")
    for item in fc.recoverable_items(ws):
        if item["type"] in ML_TYPES:
            fc.purge_item(ws, item["id"])
            print(f"purged {item['type']} {item['displayName']}")
    ml_items.ensure(fc, ws)
    print("recreated the experiment and model items (empty)")
    for entry in fc.onelake_list(ws, lh, "Tables/ds"):
        if str(entry.get("isDirectory")).lower() == "true":
            table = entry["name"].rstrip("/").rsplit("/", 1)[-1]
            fc.onelake_delete(ws, lh, f"Tables/ds/{table}")
            print(f"deleted table ds.{table}")
    fc.onelake_delete(ws, lh, "Files/verify/latest.json")
