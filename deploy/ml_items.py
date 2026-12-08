"""The ML experiment and model items, always created through the Fabric API.

`mlflow.set_experiment` can create an experiment implicitly, but once an experiment item with that name has been deleted
(even permanently purged) the implicit path fails with PERMISSION_DENIED. Creating the item through the API works every
time, and MLflow then finds it by name.
"""
from __future__ import annotations

import time
from typing import Callable

from deploy.client import Fabric, FabricError

EXPERIMENT = "exp_ds_credit_risk"
MODEL = "ml_ds_credit_risk_pd"
ML_ITEMS = [("MLExperiment", EXPERIMENT), ("MLModel", MODEL)]
NOT_YET = "ItemDisplayNameNotAvailableYet"


def _ensure_one(fc: Fabric, ws: str, item_type: str, name: str, sleep: Callable[[float], None], wait_seconds: float, interval: float) -> str:
    """After a permanent delete Fabric frees the name only after some minutes (409 ItemDisplayNameNotAvailableYet): wait for it."""
    waited = 0.0
    while True:
        try:
            return fc.ensure_item(ws, name, item_type)["id"]
        except FabricError as exc:
            if NOT_YET not in str(exc) or waited >= wait_seconds:
                raise
            print(f"{name} is not available yet after the purge; waiting {interval:.0f} s ({waited:.0f}/{wait_seconds:.0f} s)", flush=True)
            sleep(interval)
            waited += interval


def ensure(fc: Fabric, ws: str, sleep: Callable[[float], None] = time.sleep, wait_seconds: float = 1500, interval: float = 15) -> dict[str, str]:
    """Create the experiment and model items if they are missing. Returns {name: item id}."""
    return {name: _ensure_one(fc, ws, item_type, name, sleep, wait_seconds, interval) for item_type, name in ML_ITEMS}
