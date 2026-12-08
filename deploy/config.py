"""Deployment settings: defaults, then config/deploy.json, then environment overrides."""
from __future__ import annotations

import json
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Mapping

ROOT = Path(__file__).resolve().parents[1]
CONFIG_FILE = ROOT / "config" / "deploy.json"


def _notebooks() -> list[str]:
    return [
        "nb_ds_00_generate_data",
        "nb_ds_01_spark_ml",
        "nb_ds_02_data_wrangler",
        "nb_ds_03_mlflow_registry",
        "nb_ds_04_automl_synapseml",
        "nb_ds_05_batch_scoring",
    ]


@dataclass
class Config:
    workspace: str = "OSFI-DS-Demo"
    capacity: str = "fabric64nsocdn"
    runtime: str = "1.3"
    spark_node: str = "medium"
    notebooks: list[str] = field(default_factory=_notebooks)
    pipeline: str = "pl_ds_monthly_scoring"
    ops_notebook: str = "zz_verify_ds"
    marker: str = "osfi-ds-demo:managed"


def load_config(path: Path = CONFIG_FILE, env: Mapping[str, str] | None = None) -> Config:
    """Defaults, overridden by the JSON file, overridden by OSFI_WORKSPACE and OSFI_CAPACITY."""
    cfg = Config()
    if path.exists():
        known = {f.name for f in fields(Config)}
        for key, value in json.loads(path.read_text(encoding="utf-8")).items():
            if key in known:
                setattr(cfg, key, value)
    env = env or {}
    if env.get("OSFI_WORKSPACE"):
        cfg.workspace = env["OSFI_WORKSPACE"]
    if env.get("OSFI_CAPACITY"):
        cfg.capacity = env["OSFI_CAPACITY"]
    return cfg
