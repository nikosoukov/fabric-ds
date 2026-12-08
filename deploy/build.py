"""Pure builders: library wheel, environment, notebook and pipeline definitions."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

from deploy.client import b64
from tools.nbbuild import contract_violations, parse_percent, to_ipynb

ROOT = Path(__file__).resolve().parents[1]
ENV_NAME = "env_ds_osfi"
# (cores, memory in GB, max executors) per node size
NODES = {"small": (4, 28, 2), "medium": (8, 56, 3)}


def source_fingerprint(root: Path = ROOT) -> str:
    """Hash of the helper and generator sources, so the environment republishes only when they change."""
    digest = hashlib.sha256()
    files = sorted([*(root / "src" / "ds_helpers").rglob("*.py"), *(root / "data_gen").rglob("*.py"), root / "pyproject.toml"])
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def wheel_path(root: Path = ROOT) -> Path:
    dist = root / "dist"
    for old in dist.glob("ds_helpers-*.whl") if dist.exists() else []:
        old.unlink()
    subprocess.run([sys.executable, "-m", "pip", "wheel", ".", "--no-deps", "-w", "dist", "-q"], cwd=root, check=True)
    return next(dist.glob("ds_helpers-*.whl"))


def env_definition(wheel: Path, runtime: str, spark_node: str) -> dict:
    cores, memory, executors = NODES[spark_node]
    compute = (
        "enable_native_execution_engine: false\n"
        f"driver_cores: {cores}\ndriver_memory: {memory}g\n"
        f"executor_cores: {cores}\nexecutor_memory: {memory}g\n"
        "dynamic_executor_allocation:\n  enabled: true\n  min_executors: 1\n"
        f"  max_executors: {executors}\n"
        f"runtime_version: {runtime}\n"
    )
    return {"parts": [
        {"path": f"Libraries/CustomLibraries/{wheel.name}", "payload": b64(wheel.read_bytes()), "payloadType": "InlineBase64"},
        {"path": "Setting/Sparkcompute.yml", "payload": b64(compute), "payloadType": "InlineBase64"},
    ]}


def notebook_definition(py_path: Path, st: dict) -> dict:
    """Percent-format source -> contract check -> Fabric ipynb definition with lakehouse and environment attached."""
    cells = parse_percent(py_path.read_text(encoding="utf-8"))
    problems = contract_violations(cells, py_path.stem)
    if problems:
        raise ValueError(f"{py_path.name} breaks the cell contract:\n" + "\n".join(problems))
    lakehouse = {
        "default_lakehouse": st["lh_ds"], "default_lakehouse_name": "lh_ds",
        "default_lakehouse_workspace_id": st["ws"], "known_lakehouses": [{"id": st["lh_ds"]}],
    }
    notebook = to_ipynb(cells, lakehouse=lakehouse, environment={"environmentId": st["env"], "workspaceId": st["ws"]})
    return {"format": "ipynb", "parts": [
        {"path": "notebook-content.ipynb", "payload": b64(json.dumps(notebook, indent=1)), "payloadType": "InlineBase64"}]}


def _nb_activity(name: str, nb_id: str, ws: str, params: dict, timeout: str = "0.00:45:00") -> dict:
    return {
        "name": name, "type": "TridentNotebook", "dependsOn": [],
        "policy": {"timeout": timeout, "retry": 0, "retryIntervalInSeconds": 30, "secureInput": False, "secureOutput": False},
        "typeProperties": {"notebookId": nb_id, "workspaceId": ws, "parameters": {
            key: {"value": {"value": value, "type": "Expression"} if isinstance(value, str) and value.startswith("@") else value, "type": kind}
            for key, (value, kind) in params.items()}},
    }


def _alert_activity(name: str, message: str, depends: list | None = None) -> dict:
    """Teams or Outlook needs a connection created in the UI. The Fail activity makes the branch visible and
    raises a failed run in the Monitoring hub; swap it for a Teams or Outlook activity after creating the connection."""
    return {"name": name, "type": "Fail", "dependsOn": depends or [],
            "typeProperties": {"message": {"value": message, "type": "Expression"}, "errorCode": "ALERT"}}


def pipeline_definition(st: dict) -> dict:
    ws, nb = st["ws"], st["nb"]["nb_ds_05_batch_scoring"]
    score = _nb_activity("Score loan book", nb, ws, {
        "model_name": ("@pipeline().parameters.model_name", "string"),
        "model_version": ("@pipeline().parameters.model_version", "int"),
        "score_date": ("@pipeline().parameters.score_date", "string"),
        "simulate_drift": ("@pipeline().parameters.simulate_drift", "bool"),
    })
    drift = {
        "name": "Drift failed?", "type": "IfCondition",
        "dependsOn": [{"activity": "Score loan book", "dependencyConditions": ["Succeeded"]}],
        "typeProperties": {
            "expression": {"value": "@equals(json(activity('Score loan book').output.result.exitValue).drift_status, 'fail')", "type": "Expression"},
            "ifTrueActivities": [_alert_activity(
                "Post drift alert",
                "PSI drift FAILED for ml_ds_credit_risk_pd. Pipeline run @{pipeline().RunId}. Details: @{activity('Score loan book').output.result.exitValue}")],
            "ifFalseActivities": [],
        },
    }
    failure = _alert_activity(
        "Post failure alert", "Scoring pipeline failed. Run @{pipeline().RunId}. Check the Monitoring hub.",
        depends=[{"activity": "Score loan book", "dependencyConditions": ["Failed"]}])
    content = {"properties": {
        "description": "Demo 5: score the loan book with an explicit model version, check drift, alert on failure. Synthetic data only.",
        "activities": [score, drift, failure],
        "parameters": {
            "model_name": {"type": "string", "defaultValue": "ml_ds_credit_risk_pd"},
            "model_version": {"type": "int", "defaultValue": 2},
            "score_date": {"type": "string", "defaultValue": "2025-12-31"},
            "simulate_drift": {"type": "bool", "defaultValue": False},
        },
    }}
    return {"parts": [{"path": "pipeline-content.json", "payload": b64(json.dumps(content, indent=1)), "payloadType": "InlineBase64"}]}
