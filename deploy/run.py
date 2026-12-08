"""Run the demo notebooks and the pipeline through the Jobs API, one at a time, and stop at the first failure."""
from __future__ import annotations

import re
from datetime import datetime

from deploy.client import Fabric, FabricError
from deploy.config import Config
from deploy.preflight import pick_capacity

PORTAL = "https://app.fabric.microsoft.com/groups"


def _parse_time(text: str) -> datetime:
    text = re.sub(r"(\.\d{6})\d+", r"\1", text.replace("Z", "+00:00"))
    return datetime.fromisoformat(text)


def duration_seconds(job: dict) -> float | None:
    if not job.get("startTimeUtc") or not job.get("endTimeUtc"):
        return None
    return (_parse_time(job["endTimeUtc"]) - _parse_time(job["startTimeUtc"])).total_seconds()


def _typed(params: dict) -> dict:
    kinds = {bool: "bool", int: "int", float: "float", str: "string"}
    return {key: {"value": value, "type": kinds[type(value)]} for key, value in params.items()}


def _result(name: str, link: str, job: dict) -> dict:
    if job.get("status") != "Completed":
        reason = job.get("failureReason") or {}
        raise FabricError(f"{name} {job.get('status')}: {reason.get('message') or reason.get('errorCode') or 'no reason given'}. Open {link}")
    return {"name": name, "status": "Completed", "seconds": duration_seconds(job), "location": job.get("location")}


def notebook(fc: Fabric, ws: str, nb_id: str, name: str, params: dict | None = None, timeout: int = 3600) -> dict:
    data = {"parameters": _typed(params)} if params else None
    job = fc.run_job(ws, nb_id, "RunNotebook", data, timeout=timeout)
    return _result(name, f"{PORTAL}/{ws}/synapsenotebooks/{nb_id}", job)


def pipeline(fc: Fabric, ws: str, pl_id: str, name: str, params: dict | None = None, timeout: int = 3600) -> dict:
    data = {"parameters": params} if params else None
    job = fc.run_job(ws, pl_id, "Pipeline", data, timeout=timeout)
    return _result(name, f"{PORTAL}/{ws}/pipelines/{pl_id}", job)


def all(fc: Fabric, cfg: Config, st: dict, only: str | None = None) -> list[dict]:  # noqa: A001 - name fixed by the plan
    """Notebooks in `cfg.notebooks` order, then the pipeline. `only` names a single notebook or the pipeline."""
    pick_capacity(fc.list("/capacities"), cfg.capacity or None)  # raises with the state when it is not Active
    plan = [("notebook", name, st.get("nb", {}).get(name)) for name in cfg.notebooks]
    plan.append(("pipeline", cfg.pipeline, st.get("pl", {}).get(cfg.pipeline)))
    if only:
        plan = [p for p in plan if p[1] == only]
        if not plan:
            raise FabricError(f"unknown item '{only}'; choose from {[*cfg.notebooks, cfg.pipeline]}")
    missing = [name for _, name, item_id in plan if not item_id]
    if missing:
        raise FabricError(f"{missing} not deployed; run `python -m deploy up` first")
    results = []
    for kind, name, item_id in plan:
        print(f"== run {name}", flush=True)
        runner = notebook if kind == "notebook" else pipeline
        result = runner(fc, st["ws"], item_id, name)
        print(f"   {name}: {result['status']} in {result['seconds']:.0f}s", flush=True)
        results.append(result)
    return results
