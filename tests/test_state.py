import pytest

from deploy.client import FabricError
from deploy.config import Config
from deploy.state import refresh_state


class FakeFabric:
    def __init__(self, workspace, items):
        self.workspace, self._items = workspace, items

    def find_workspace(self, name):
        return self.workspace

    def items(self, ws, type_=None):
        return self._items


def test_refresh_state_maps_items_by_name_and_type():
    items = [
        {"id": "l1", "displayName": "lh_ds", "type": "Lakehouse"},
        {"id": "l2", "displayName": "lh_silver", "type": "Lakehouse"},
        {"id": "e1", "displayName": "env_ds_osfi", "type": "Environment"},
        {"id": "n1", "displayName": "nb_ds_01_spark_ml", "type": "Notebook"},
        {"id": "p1", "displayName": "pl_ds_monthly_scoring", "type": "DataPipeline"},
        {"id": "x1", "displayName": "exp_ds_credit_risk", "type": "MLExperiment"},
    ]
    st = refresh_state(FakeFabric({"id": "ws1"}, items), Config(), {})
    assert st["ws"] == "ws1" and st["lh_ds"] == "l1" and st["lh_silver"] == "l2" and st["env"] == "e1"
    assert st["nb"] == {"nb_ds_01_spark_ml": "n1"} and st["pl"] == {"pl_ds_monthly_scoring": "p1"}


def test_refresh_state_without_workspace_points_to_up():
    with pytest.raises(FabricError, match="deploy up"):
        refresh_state(FakeFabric(None, []), Config(), {})
