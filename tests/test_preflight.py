import json

import pytest

from deploy.client import FabricError
from deploy.config import Config, load_config
from deploy.preflight import busy_jobs, pick_capacity
from deploy.preflight import run as preflight_run
from deploy.state import load_state, save_state

CAPS = [
    {"id": "c1", "displayName": "fabric64nsocdn", "sku": "F64", "region": "Canada Central", "state": "Active"},
    {"id": "c2", "displayName": "other-f128", "sku": "F128", "region": "Canada Central", "state": "Active"},
    {"id": "c3", "displayName": "trial", "sku": "FT1", "region": "West Central US", "state": "Active"},
    {"id": "c4", "displayName": "paused-f256", "sku": "F256", "region": "Canada Central", "state": "Paused"},
]


def test_pick_capacity_prefers_named_active():
    assert pick_capacity(CAPS, "fabric64nsocdn")["id"] == "c1"
    assert pick_capacity(CAPS, "c1")["displayName"] == "fabric64nsocdn"


def test_pick_capacity_rejects_paused_with_state_in_message():
    with pytest.raises(FabricError, match="Paused"):
        pick_capacity(CAPS, "paused-f256")


def test_pick_capacity_unknown_name_lists_available():
    with pytest.raises(FabricError, match="fabric64nsocdn"):
        pick_capacity(CAPS, "nope")


def test_pick_capacity_falls_back_to_largest_active_f_sku():
    assert pick_capacity(CAPS, None)["id"] == "c2"


def test_pick_capacity_without_active_f_sku_lists_states():
    with pytest.raises(FabricError, match="Paused"):
        pick_capacity([CAPS[2], CAPS[3]], None)


class FakeFabric:
    def __init__(self, workspace=None, jobs=None):
        self.workspace = workspace
        self.jobs = jobs or {}

    def whoami(self):
        return {"user": "u@example.com", "tenant": "t-1"}

    def list(self, path):
        assert path == "/capacities"
        return CAPS

    def find_workspace(self, name):
        return self.workspace

    def items(self, ws, type_=None):
        return [{"id": "n1", "displayName": "nb_ds_04", "type": "Notebook"}, {"id": "l1", "displayName": "lh", "type": "Lakehouse"}]

    def job_instances(self, ws, item_id):
        return self.jobs.get(item_id, [])


def _cfg():
    return Config()


def test_busy_jobs_reports_in_progress_only():
    fc = FakeFabric(jobs={"n1": [{"status": "InProgress"}, {"status": "Completed"}]})
    assert busy_jobs(fc, "ws") == ["nb_ds_04: InProgress"]
    assert busy_jobs(FakeFabric(jobs={"n1": [{"status": "Completed"}]}), "ws") == []


def test_preflight_refuses_when_job_in_progress():
    ws = {"id": "ws1", "description": f"demo {_cfg().marker}"}
    fc = FakeFabric(workspace=ws, jobs={"n1": [{"status": "InProgress"}]})
    with pytest.raises(FabricError, match="InProgress"):
        preflight_run(fc, _cfg())


def test_preflight_force_allows():
    ws = {"id": "ws1", "description": f"demo {_cfg().marker}"}
    fc = FakeFabric(workspace=ws, jobs={"n1": [{"status": "InProgress"}]})
    result = preflight_run(fc, _cfg(), force=True)
    assert result["capacity"]["id"] == "c1" and result["workspace_id"] == "ws1"


def test_preflight_refuses_unmarked_existing_workspace():
    fc = FakeFabric(workspace={"id": "ws9", "description": "someone else's"})
    with pytest.raises(FabricError, match="not managed"):
        preflight_run(fc, _cfg())


def test_preflight_ok_when_workspace_does_not_exist_yet():
    result = preflight_run(FakeFabric(workspace=None), _cfg())
    assert result["workspace_id"] is None and result["user"] == "u@example.com"


def test_load_config_applies_json_then_env(tmp_path):
    path = tmp_path / "deploy.json"
    path.write_text(json.dumps({"workspace": "From-Json", "capacity": "json-cap", "spark_node": "small"}))
    cfg = load_config(path, {"OSFI_CAPACITY": "env-cap"})
    assert (cfg.workspace, cfg.capacity, cfg.spark_node) == ("From-Json", "env-cap", "small")
    assert cfg.runtime == "1.3" and cfg.notebooks[0] == "nb_ds_00_generate_data" and len(cfg.notebooks) == 6


def test_load_config_defaults_when_file_missing(tmp_path):
    cfg = load_config(tmp_path / "missing.json", {})
    assert cfg.workspace == "OSFI-DS-Demo" and cfg.capacity == "fabric64nsocdn"


def test_state_roundtrip(tmp_path):
    path = tmp_path / "state.json"
    assert load_state(path) == {}
    save_state({"ws": "w1", "nb": {"a": "1"}}, path)
    assert load_state(path) == {"ws": "w1", "nb": {"a": "1"}}
