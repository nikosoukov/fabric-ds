import pytest

from deploy import down, reset
from deploy.client import FabricError
from deploy.config import Config

MARKED = {"id": "ws1", "displayName": "OSFI-DS-Demo", "description": f"demo {Config().marker}"}


class FakeFabric:
    def __init__(self, workspace):
        self.workspace = workspace
        self.deleted_workspaces = []
        self.deleted_items = []
        self.deleted_paths = []

    def find_workspace(self, name):
        return self.workspace

    def delete_workspace(self, ws):
        self.deleted_workspaces.append(ws)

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
