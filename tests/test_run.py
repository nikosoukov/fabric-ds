import pytest

from deploy import run
from deploy.client import FabricError
from deploy.config import Config

ACTIVE = [{"id": "c1", "displayName": "fabric64nsocdn", "sku": "F64", "region": "Canada Central", "state": "Active"}]
PAUSED = [{"id": "c1", "displayName": "fabric64nsocdn", "sku": "F64", "region": "Canada Central", "state": "Paused"}]
START, END = "2026-12-08T04:00:00.0000000Z", "2026-12-08T04:01:30.5000000Z"


class FakeFabric:
    def __init__(self, capacities=ACTIVE, outcomes=None):
        self.capacities = capacities
        self.outcomes = outcomes or {}
        self.calls = []

    def list(self, path):
        assert path == "/capacities"
        return self.capacities

    def run_job(self, ws, item_id, job_type, execution_data=None, poll=15, timeout=3600):
        self.calls.append((item_id, job_type, execution_data))
        status = self.outcomes.get(item_id, "Completed")
        job = {"status": status, "startTimeUtc": START, "endTimeUtc": END, "location": "https://x/job"}
        if status == "Failed":
            job["failureReason"] = {"message": "Spark session died", "errorCode": "SparkError"}
        return job


ST = {"ws": "ws1", "nb": {n: f"id-{n}" for n in Config().notebooks}, "pl": {"pl_ds_monthly_scoring": "id-pl"}}


def test_run_notebook_raises_with_failure_reason():
    fc = FakeFabric(outcomes={"id-nb_ds_01_spark_ml": "Failed"})
    with pytest.raises(FabricError) as err:
        run.notebook(fc, "ws1", "id-nb_ds_01_spark_ml", "nb_ds_01_spark_ml")
    assert "nb_ds_01_spark_ml" in str(err.value) and "Spark session died" in str(err.value)


def test_run_notebook_returns_seconds_and_sends_typed_parameters():
    fc = FakeFabric()
    result = run.notebook(fc, "ws1", "n1", "nb", params={"model_version": 2, "score_date": "2025-12-31", "simulate_drift": False, "x": 1.5})
    assert result["status"] == "Completed" and result["seconds"] == 90.5
    assert fc.calls[0][1] == "RunNotebook"
    assert fc.calls[0][2] == {"parameters": {
        "model_version": {"value": 2, "type": "int"}, "score_date": {"value": "2025-12-31", "type": "string"},
        "simulate_drift": {"value": False, "type": "bool"}, "x": {"value": 1.5, "type": "float"}}}


def test_run_pipeline_sends_plain_parameters():
    fc = FakeFabric()
    run.pipeline(fc, "ws1", "p1", "pl", params={"model_version": 2})
    assert fc.calls[0][1] == "Pipeline" and fc.calls[0][2] == {"parameters": {"model_version": 2}}


def test_run_all_runs_notebooks_in_order_then_pipeline():
    fc = FakeFabric()
    results = run.all(fc, Config(), ST)
    assert [r["name"] for r in results] == [*Config().notebooks, "pl_ds_monthly_scoring"]
    assert [c[0] for c in fc.calls][-1] == "id-pl"


def test_run_all_stops_at_first_failure_and_names_it():
    fc = FakeFabric(outcomes={"id-nb_ds_02_data_wrangler": "Failed"})
    with pytest.raises(FabricError, match="nb_ds_02_data_wrangler"):
        run.all(fc, Config(), ST)
    assert [c[0] for c in fc.calls] == ["id-nb_ds_00_generate_data", "id-nb_ds_01_spark_ml", "id-nb_ds_02_data_wrangler"]


def test_run_all_refuses_inactive_capacity():
    fc = FakeFabric(capacities=PAUSED)
    with pytest.raises(FabricError, match="Paused"):
        run.all(fc, Config(), ST)
    assert fc.calls == []


def test_run_all_only_runs_the_named_item():
    fc = FakeFabric()
    results = run.all(fc, Config(), ST, only="nb_ds_03_mlflow_registry")
    assert [r["name"] for r in results] == ["nb_ds_03_mlflow_registry"]
    results = run.all(fc, Config(), ST, only="pl_ds_monthly_scoring")
    assert [r["name"] for r in results] == ["pl_ds_monthly_scoring"]


def test_run_all_unknown_name_lists_choices():
    with pytest.raises(FabricError, match="nb_ds_00_generate_data"):
        run.all(FakeFabric(), Config(), ST, only="nope")


def test_run_all_skips_items_not_deployed_yet_only_if_missing_from_state():
    st = {"ws": "ws1", "nb": {"nb_ds_00_generate_data": "id0"}, "pl": {}}
    with pytest.raises(FabricError, match="not deployed"):
        run.all(FakeFabric(), Config(), st, only="nb_ds_05_batch_scoring")
