import pytest

from deploy import ml_items
from deploy.client import FabricError


class FakeFabric:
    def __init__(self, fail_times=0, message="ItemDisplayNameNotAvailableYet: not available yet"):
        self.ensured = []
        self.fail_times = fail_times
        self.message = message
        self.attempts = 0

    def ensure_item(self, ws, name, type_, definition=None, extra=None):
        self.attempts += 1
        if self.attempts <= self.fail_times:
            raise FabricError(self.message, status=409)
        self.ensured.append((ws, name, type_))
        return {"id": f"id-{name}", "displayName": name, "type": type_}


def test_ensure_creates_the_experiment_and_model_items_through_the_api():
    fc = FakeFabric()
    ids = ml_items.ensure(fc, "ws1")
    assert fc.ensured == [("ws1", "exp_ds_credit_risk", "MLExperiment"), ("ws1", "ml_ds_credit_risk_pd", "MLModel")]
    assert ids == {"exp_ds_credit_risk": "id-exp_ds_credit_risk", "ml_ds_credit_risk_pd": "id-ml_ds_credit_risk_pd"}


def test_ensure_waits_for_a_purged_name_to_become_available():
    fc = FakeFabric(fail_times=2)
    sleeps = []
    ml_items.ensure(fc, "ws1", sleep=sleeps.append)
    assert sleeps == [15, 15] and len(fc.ensured) == 2


def test_ensure_gives_up_after_the_wait_budget():
    fc = FakeFabric(fail_times=10_000)
    sleeps = []
    with pytest.raises(FabricError, match="NotAvailableYet"):
        ml_items.ensure(fc, "ws1", sleep=sleeps.append, wait_seconds=60, interval=15)
    assert sum(sleeps) == 60


def test_ensure_does_not_retry_other_errors():
    fc = FakeFabric(fail_times=10_000, message="PERMISSION_DENIED")
    with pytest.raises(FabricError, match="PERMISSION_DENIED"):
        ml_items.ensure(fc, "ws1", sleep=lambda s: None)
    assert fc.attempts == 1
