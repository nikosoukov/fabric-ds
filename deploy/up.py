"""Idempotent build of the demo workspace. Every step finds items by name and updates them in place."""
from __future__ import annotations

import time
from pathlib import Path

from deploy import ml_items
from deploy.build import ENV_NAME, ROOT, env_definition, notebook_definition, pipeline_definition, source_fingerprint, wheel_path
from deploy.client import Fabric, FabricError, token
from deploy.config import Config
from deploy.preflight import pick_capacity
from deploy.state import save_state

SILVER_ROWS = 350_000
OPS_FOLDER = "_ops"
log = print


def step_workspace(fc: Fabric, cfg: Config, st: dict) -> None:
    capacity = pick_capacity(fc.list("/capacities"), cfg.capacity or None)
    st["capacity"] = {"id": capacity["id"], "name": capacity["displayName"], "sku": capacity["sku"], "region": capacity["region"]}
    log(f"capacity: {capacity['displayName']} {capacity['sku']} {capacity['region']}")
    description = f"OSFI Fabric for Data Scientists demo. Synthetic data only. {cfg.marker}"
    st["ws"] = fc.ensure_workspace(cfg.workspace, capacity["id"], description)["id"]


def step_folder(fc: Fabric, cfg: Config, st: dict) -> None:
    st["ops_folder"] = fc.ensure_folder(st["ws"], OPS_FOLDER)["id"]


def step_lakehouses(fc: Fabric, cfg: Config, st: dict) -> None:
    for name in ("lh_silver", "lh_ds"):
        st[name] = fc.ensure_item(st["ws"], name, "Lakehouse", extra={"creationPayload": {"enableSchemas": True}})["id"]


def write_delta(uri: str, frame, storage_options: dict | None = None) -> None:
    """Overwrite a Delta table from a pandas frame. deltalake 1.x needs an Arrow object, which pandas 2.1 does not provide."""
    import pyarrow as pa
    from deltalake import write_deltalake

    write_deltalake(uri, pa.Table.from_pandas(frame, preserve_index=False), mode="overwrite", storage_options=storage_options)


def step_ml_items(fc: Fabric, cfg: Config, st: dict) -> None:
    st["ml"] = ml_items.ensure(fc, st["ws"])


def step_silver(fc: Fabric, cfg: Config, st: dict) -> None:
    """Stand-in for Tuesday's silver.customers: 350,000 synthetic customer IDs as a Delta table in lh_silver."""
    from deltalake import DeltaTable

    from data_gen.loan_book import generate_silver_customers

    options = {"bearer_token": token("https://storage.azure.com"), "use_fabric_endpoint": "true"}
    uri = f"abfss://{st['ws']}@onelake.dfs.fabric.microsoft.com/{st['lh_silver']}/Tables/silver/customers"
    try:
        if DeltaTable(uri, storage_options=options).to_pyarrow_dataset().count_rows() == SILVER_ROWS:
            log(f"silver.customers already present ({SILVER_ROWS:,} rows)")
            return
    except Exception:
        pass
    write_delta(uri, generate_silver_customers(SILVER_ROWS), options)
    log(f"wrote silver.customers ({SILVER_ROWS:,} rows) to lh_silver")


def step_shortcut(fc: Fabric, cfg: Config, st: dict) -> None:
    """Shortcut lh_ds/Tables/silver/customers -> lh_silver (same workspace), so the demo shows 'shortcut, do not copy'."""
    base = f"/workspaces/{st['ws']}/items/{st['lh_ds']}/shortcuts"
    existing = fc.get(base).get("value", [])
    if any(s["name"] == "customers" and s["path"].rstrip("/").endswith("Tables/silver") for s in existing):
        log("shortcut already present")
        return
    body = {"path": "Tables/silver", "name": "customers",
            "target": {"oneLake": {"workspaceId": st["ws"], "itemId": st["lh_silver"], "path": "Tables/silver/customers"}}}
    fc.request("POST", base + "?shortcutConflictPolicy=Abort", body, ok=(200, 201))
    log("created shortcut lh_ds/Tables/silver/customers -> lh_silver")


def _publish_state(fc: Fabric, ws: str, env_id: str) -> str | None:
    props = fc.get(f"/workspaces/{ws}/environments/{env_id}", retry_404=True).get("properties", {})
    return props.get("publishDetails", {}).get("state")


def step_env(fc: Fabric, cfg: Config, st: dict) -> None:
    """env_ds_osfi: runtime pin, Spark compute and the ds_helpers wheel. Republished only when the sources change."""
    ws = st["ws"]
    env = fc.find_item(ws, ENV_NAME, "Environment") or fc.create_item(ws, ENV_NAME, "Environment")
    st["env"] = env["id"]
    fingerprint = source_fingerprint()
    if st.get("env_fingerprint") == fingerprint and _publish_state(fc, ws, env["id"]) == "Success":
        log("environment is current; not republishing")
        return
    wheel = wheel_path()
    fc.update_definition(ws, env["id"], env_definition(wheel, cfg.runtime, cfg.spark_node))
    log(f"staged {wheel.name}; publishing (several minutes)")
    try:
        fc.request("POST", f"/workspaces/{ws}/environments/{env['id']}/staging/publish", wait_lro=True)
    except FabricError as exc:
        if "already in progress" not in str(exc):
            raise
        log("a publish is already running; waiting for it")
    state = None
    for _ in range(120):
        state = _publish_state(fc, ws, env["id"])
        log(f"publish state: {state}")
        if state in ("Success", "Failed", "Cancelled"):
            break
        time.sleep(30)
    if state != "Success":
        raise FabricError(f"environment publish ended in state {state}")
    st["env_fingerprint"] = fingerprint


def _notebook_sources() -> list[Path]:
    return [*sorted((ROOT / "notebooks").glob("*.py")), *sorted((ROOT / "ops").glob("*.py"))]


def step_notebooks(fc: Fabric, cfg: Config, st: dict) -> None:
    st.setdefault("nb", {})
    for path in _notebook_sources():
        extra = {"folderId": st["ops_folder"]} if path.stem.startswith("zz_") else None
        item = fc.ensure_item(st["ws"], path.stem, "Notebook", notebook_definition(path, st), extra=extra)
        st["nb"][path.stem] = item["id"]


def step_pipeline(fc: Fabric, cfg: Config, st: dict) -> None:
    if "nb_ds_05_batch_scoring" not in st.get("nb", {}):
        log("pipeline skipped: nb_ds_05_batch_scoring is not deployed yet")
        return
    item = fc.ensure_item(st["ws"], cfg.pipeline, "DataPipeline", pipeline_definition(st))
    st.setdefault("pl", {})[cfg.pipeline] = item["id"]


STEPS = {
    "workspace": step_workspace, "folder": step_folder, "lakehouses": step_lakehouses, "ml_items": step_ml_items, "silver": step_silver,
    "shortcut": step_shortcut, "env": step_env, "notebooks": step_notebooks, "pipeline": step_pipeline,
}


def run(fc: Fabric, cfg: Config, st: dict, steps: list[str] | None = None) -> None:
    unknown = [s for s in steps or [] if s not in STEPS]
    if unknown:
        raise FabricError(f"unknown step(s) {unknown}; choose from {list(STEPS)}")
    for name in steps or list(STEPS):
        log(f"== {name}")
        STEPS[name](fc, cfg, st)
        save_state(st)
