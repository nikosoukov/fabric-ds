import json

from deploy import verify
from deploy.config import Config

CFG = Config()
GOOD_ITEMS = [
    {"displayName": "lh_silver", "type": "Lakehouse"}, {"displayName": "lh_ds", "type": "Lakehouse"},
    {"displayName": "env_ds_osfi", "type": "Environment"},
    *[{"displayName": n, "type": "Notebook"} for n in [*CFG.notebooks, CFG.ops_notebook]],
    {"displayName": "exp_ds_credit_risk", "type": "MLExperiment"},
    {"displayName": "ml_ds_credit_risk_pd", "type": "MLModel"},
    {"displayName": "pl_ds_monthly_scoring", "type": "DataPipeline"},
]


def _by_name(checks):
    return {c["name"]: c for c in checks}


def test_check_items_all_present_and_only_expected_experiment():
    checks = _by_name(verify.check_items(GOOD_ITEMS, CFG))
    assert all(c["ok"] for c in checks.values())
    assert "only_expected_experiment" in checks and "item:ml_ds_credit_risk_pd" in checks


def test_check_items_reports_missing_item_and_extra_experiment():
    items = [i for i in GOOD_ITEMS if i["displayName"] != "ml_ds_credit_risk_pd"]
    items.append({"displayName": "nb_ds_04_automl_synapseml", "type": "MLExperiment"})
    checks = _by_name(verify.check_items(items, CFG))
    assert checks["item:ml_ds_credit_risk_pd"]["ok"] is False
    assert checks["only_expected_experiment"]["ok"] is False
    assert "nb_ds_04_automl_synapseml" in checks["only_expected_experiment"]["detail"]


class FakeFabric:
    def __init__(self, items, results, notebook_status="Completed"):
        self._items, self._results, self.notebook_status = items, results, notebook_status
        self.deleted = []

    def items(self, ws, type_=None):
        return self._items

    def onelake_delete(self, ws, item, path):
        self.deleted.append(path)

    def onelake_read(self, ws, item, path):
        assert path == "Files/verify/latest.json"
        return json.dumps(self._results).encode()

    def run_job(self, ws, item_id, job_type, execution_data=None, poll=15, timeout=3600):
        return {"status": self.notebook_status, "startTimeUtc": "2026-12-08T04:00:00Z", "endTimeUtc": "2026-12-08T04:00:10Z",
                "failureReason": {"message": "boom"}}

    def job_instances(self, ws, item_id):
        return [{"status": "Completed", "startTimeUtc": "2026-12-08T04:00:00Z", "endTimeUtc": "2026-12-08T04:01:00Z"}]


ST = {"ws": "ws1", "lh_ds": "lh1", "nb": {**{n: f"id-{n}" for n in CFG.notebooks}, CFG.ops_notebook: "id-ops"}}
SQL_OK = lambda sql: 497_500

GOOD = {"ok": True, "checks": [{"name": "loan_book_rows", "ok": True, "detail": "500000"}]}
BAD = {"ok": False, "checks": [{"name": "v2_beats_v1", "ok": False, "detail": "0.80 < 0.83"}]}


def test_verify_returns_zero_and_writes_evidence_when_everything_passes(tmp_path):
    fc = FakeFabric(GOOD_ITEMS, GOOD)
    assert verify.run(fc, CFG, ST, evidence_dir=tmp_path, sql_count=SQL_OK) == 0
    files = list(tmp_path.glob("verify-*.json"))
    assert len(files) == 1
    evidence = json.loads(files[0].read_text())
    assert evidence["ok"] is True and evidence["durations"]["nb_ds_01_spark_ml"] == 60.0
    assert "Files/verify/latest.json" in fc.deleted  # stale results are removed before the run


def test_verify_returns_nonzero_on_failed_check(tmp_path):
    assert verify.run(FakeFabric(GOOD_ITEMS, BAD), CFG, ST, evidence_dir=tmp_path, sql_count=SQL_OK) == 1


def test_verify_returns_nonzero_when_the_verify_notebook_fails(tmp_path):
    assert verify.run(FakeFabric(GOOD_ITEMS, GOOD, notebook_status="Failed"), CFG, ST, evidence_dir=tmp_path, sql_count=SQL_OK) == 1


def test_verify_returns_nonzero_when_an_item_is_missing(tmp_path):
    items = [i for i in GOOD_ITEMS if i["displayName"] != "env_ds_osfi"]
    assert verify.run(FakeFabric(items, GOOD), CFG, ST, evidence_dir=tmp_path, sql_count=SQL_OK) == 1


def test_verify_returns_nonzero_when_the_sql_endpoint_check_fails(tmp_path):
    def broken(sql):
        raise RuntimeError("login timeout")

    import deploy.verify as verify_module

    original = verify_module.check_sql_endpoint
    verify_module.check_sql_endpoint = lambda count_fn: original(count_fn, sleep=lambda s: None, timeout=20, interval=20)
    try:
        assert verify.run(FakeFabric(GOOD_ITEMS, GOOD), CFG, ST, evidence_dir=tmp_path, sql_count=broken) == 1
    finally:
        verify_module.check_sql_endpoint = original
