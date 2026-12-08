"""Acceptance verification: item checks here, data and MLflow checks in the ops notebook, evidence on disk."""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from deploy import run as runner
from deploy import sqlendpoint
from deploy.client import Fabric, FabricError
from deploy.config import Config
from ds_helpers.retry import wait_until

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE_DIR = ROOT / "docs" / "evidence"
EXPERIMENT = "exp_ds_credit_risk"
MODEL = "ml_ds_credit_risk_pd"


def check_items(items: list[dict], cfg: Config) -> list[dict]:
    """Every deck item exists by name and type, and no experiment other than exp_ds_credit_risk exists."""
    present = {(i["type"], i["displayName"]) for i in items}
    expected = [
        ("Lakehouse", "lh_silver"), ("Lakehouse", "lh_ds"), ("Environment", "env_ds_osfi"),
        *[("Notebook", n) for n in cfg.notebooks], ("Notebook", cfg.ops_notebook),
        ("MLExperiment", EXPERIMENT), ("MLModel", MODEL), ("DataPipeline", cfg.pipeline),
    ]
    checks = [{"name": f"item:{name}", "ok": (kind, name) in present, "detail": kind if (kind, name) in present else f"missing {kind}"}
              for kind, name in expected]
    extra = sorted(name for kind, name in present if kind == "MLExperiment" and name != EXPERIMENT)
    checks.append({"name": "only_expected_experiment", "ok": not extra,
                   "detail": f"unexpected experiments: {extra}" if extra else f"{EXPERIMENT} only"})
    return checks


def read_results(fc: Fabric, ws: str, lh_ds: str) -> dict:
    return json.loads(fc.onelake_read(ws, lh_ds, "Files/verify/latest.json"))


def check_sql_endpoint(count_fn: Callable[[str], int], sleep: Callable[[float], None] = time.sleep, timeout: float = 300, interval: float = 20) -> dict:
    """T-SQL on the lakehouse SQL analytics endpoint sees the scores, and as many rows as the feature table.

    The endpoint syncs the Delta tables a little after they are written, so the check polls instead of failing at once.
    """
    name = "sql_analytics_endpoint_serves_scores"
    seen: dict = {}

    def ready() -> bool:
        try:
            seen["scores"] = count_fn("SELECT COUNT(*) FROM ds.loan_scores WHERE score_date = '2025-12-31'")
            seen["features"] = count_fn("SELECT COUNT(*) FROM ds.loan_features")
            seen.pop("error", None)
        except Exception as exc:
            seen["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
            return False
        return seen["scores"] > 0 and seen["scores"] == seen["features"]

    if wait_until(ready, timeout=timeout, interval=interval, sleep=sleep):
        return {"name": name, "ok": True, "detail": f"T-SQL on the endpoint: {seen['scores']:,} scores = {seen['features']:,} feature rows"}
    if seen.get("error"):
        detail = seen["error"]
    elif "scores" in seen:
        detail = f"endpoint counts {seen['scores']:,} scores vs {seen['features']:,} feature rows"
    else:
        detail = "no answer"
    return {"name": name, "ok": False, "detail": detail}


def _durations(fc: Fabric, cfg: Config, st: dict) -> dict:
    out = {}
    ids = {**st.get("nb", {}), **st.get("pl", {})}
    for name in [*cfg.notebooks, cfg.pipeline]:
        if name in ids:
            jobs = fc.job_instances(st["ws"], ids[name])
            if jobs:
                out[name] = runner.duration_seconds(jobs[0])
    return out


def run(fc: Fabric, cfg: Config, st: dict, evidence_dir: Path = EVIDENCE_DIR, sql_count: Callable[[str], int] | None = None) -> int:
    ws, lh = st["ws"], st["lh_ds"]
    checks = check_items(fc.items(ws), cfg)
    fc.onelake_delete(ws, lh, "Files/verify/latest.json")  # never trust a stale result file
    ops_id = st.get("nb", {}).get(cfg.ops_notebook)
    if not ops_id:
        checks.append({"name": "verify_notebook", "ok": False, "detail": f"{cfg.ops_notebook} is not deployed"})
    else:
        try:
            runner.notebook(fc, ws, ops_id, cfg.ops_notebook)
            checks += read_results(fc, ws, lh)["checks"]
        except FabricError as exc:
            checks.append({"name": "verify_notebook", "ok": False, "detail": str(exc)})
    try:
        if sql_count is None:
            server = fc.get(f"/workspaces/{ws}/lakehouses/{lh}")["properties"]["sqlEndpointProperties"]["connectionString"]
            sql_count = sqlendpoint.scalar_counter(server, "lh_ds")
        checks.append(check_sql_endpoint(sql_count))
    except Exception as exc:  # a missing driver or a failed lookup is a failed check, not a crash
        checks.append({"name": "sql_analytics_endpoint_serves_scores", "ok": False, "detail": f"{type(exc).__name__}: {str(exc)[:240]}"})
    ok = all(c["ok"] for c in checks) if checks else False
    for check in checks:
        print(f"[{'ok' if check['ok'] else 'FAIL'}] {check['name']}: {check['detail']}")
    now = datetime.now(timezone.utc)
    evidence = {"utc": now.isoformat(timespec="seconds"), "workspace": cfg.workspace, "capacity": st.get("capacity"),
                "ok": ok, "checks": checks, "durations": _durations(fc, cfg, st)}
    evidence_dir.mkdir(parents=True, exist_ok=True)
    path = evidence_dir / f"verify-{now:%Y%m%dT%H%M%SZ}.json"
    path.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(f"{'PASS' if ok else 'FAIL'}: {sum(c['ok'] for c in checks)}/{len(checks)} checks; evidence {path}")
    return 0 if ok else 1
