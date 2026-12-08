import pytest

from deploy import down, reset
from deploy.client import FabricError
from deploy.config import Config

MARKED = {"id": "ws1", "displayName": "OSFI-DS-Demo", "description": f"demo {Config().marker}"}


class FakeFabric:
    def __init__(self, workspace, recoverable=None):
        self.workspace = workspace
        self.recoverable = recoverable if recoverable is not None else [
            {"id": "e1", "displayName": "exp_ds_credit_risk", "type": "MLExperiment"},
            {"id": "m1", "displayName": "ml_ds_credit_risk_pd", "type": "MLModel"},
            {"id": "old-model", "displayName": "zz_probe_lgbm", "type": "MLModel"},
            {"id": "old-nb", "displayName": "zz_probe", "type": "Notebook"},
        ]
        self.deleted_workspaces = []
        self.deleted_items = []
        self.purged = []
        self.deleted_paths = []
        self.ensured = []

    def ensure_item(self, ws, name, type_, definition=None, extra=None):
        self.ensured.append((name, type_))
        return {"id": f"new-{name}", "displayName": name, "type": type_}

    def find_workspace(self, name):
        return self.workspace

    def delete_workspace(self, ws):
        self.deleted_workspaces.append(ws)

    def recoverable_items(self, ws):
        return self.recoverable

    def purge_item(self, ws, item_id):
        self.purged.append(item_id)

    def items(self, ws, type_=None):
        everything = [
            {"id": "e1", "displayName": "exp_ds_credit_risk", "type": "MLExperiment"},
            {"id": "e2", "displayName": "nb_ds_04_automl_synapseml", "type": "MLExperiment"},
            {"id": "m1", "displayName": "ml_ds_credit_risk_pd", "type": "MLModel"},
            {"id": "n1", "displayName": "nb_ds_01_spark_ml", "type": "Notebook"},
            {"id": "l1", "displayName": "lh_ds", "type": "Lakehouse"},
        ]
        return [i for i in everything if type_ is None or i["type"] == type_]

    def delete_item(self, ws, item_id):
        self.deleted_items.append(item_id)

    def onelake_list(self, ws, item, path, recursive=False):
        if path == "Tables/ds":
            return [{"name": f"{item}/Tables/ds/loan_book", "isDirectory": "true"},
                    {"name": f"{item}/Tables/ds/loan_scores", "isDirectory": "true"}]
        return []

    def onelake_delete(self, ws, item, path):
        self.deleted_paths.append(path)


def test_down_refuses_unmarked_workspace():
    fc = FakeFabric({"id": "ws9", "displayName": "OSFI-DS-Demo", "description": "hand made"})
    with pytest.raises(FabricError, match="not managed"):
        down.run(fc, Config(), yes=True)
    assert fc.deleted_workspaces == []


def test_down_requires_yes():
    fc = FakeFabric(MARKED)
    with pytest.raises(FabricError, match="--yes"):
        down.run(fc, Config(), yes=False)
    assert fc.deleted_workspaces == []


def test_down_deletes_marked_workspace():
    fc = FakeFabric(MARKED)
    down.run(fc, Config(), yes=True)
    assert fc.deleted_workspaces == ["ws1"]


def test_down_is_a_no_op_when_workspace_missing():
    fc = FakeFabric(None)
    down.run(fc, Config(), yes=True)
    assert fc.deleted_workspaces == []


def test_reset_only_deletes_ml_items_and_ds_tables():
    fc = FakeFabric(MARKED)
    st = {"ws": "ws1", "lh_ds": "lh1"}
    reset.run(fc, Config(), st)
    assert sorted(fc.deleted_items) == ["e1", "e2", "m1"]
    assert sorted(fc.deleted_paths) == ["Files/verify/latest.json", "Tables/ds/loan_book", "Tables/ds/loan_scores"]


def test_reset_permanently_purges_ml_items_so_the_experiment_name_can_be_reused():
    """A soft-deleted experiment makes mlflow.set_experiment fail with PERMISSION_DENIED, so ML items must be purged."""
    fc = FakeFabric(MARKED)
    reset.run(fc, Config(), {"ws": "ws1", "lh_ds": "lh1"})
    assert sorted(fc.purged) == ["e1", "m1", "old-model"]  # ML items only, including ones soft-deleted earlier
    assert "old-nb" not in fc.purged


def test_reset_recreates_the_ml_items_through_the_api_after_purging():
    """Only API creation works after a delete: mlflow.set_experiment on a deleted name fails with PERMISSION_DENIED."""
    fc = FakeFabric(MARKED)
    reset.run(fc, Config(), {"ws": "ws1", "lh_ds": "lh1"})
    assert fc.ensured == [("exp_ds_credit_risk", "MLExperiment"), ("ml_ds_credit_risk_pd", "MLModel")]
