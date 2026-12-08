"""Acceptance verification: item checks here, data and MLflow checks in the ops notebook, evidence on disk."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from deploy import run as runner
from deploy.client import Fabric, FabricError
from deploy.config import Config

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


def _durations(fc: Fabric, cfg: Config, st: dict) -> dict:
    out = {}
    ids = {**st.get("nb", {}), **st.get("pl", {})}
    for name in [*cfg.notebooks, cfg.pipeline]:
        if name in ids:
            jobs = fc.job_instances(st["ws"], ids[name])
            if jobs:
                out[name] = runner.duration_seconds(jobs[0])
    return out


def run(fc: Fabric, cfg: Config, st: dict, evidence_dir: Path = EVIDENCE_DIR) -> int:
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
