import sys
import types

import numpy as np
import pandas as pd

from ds_helpers.cleaning import PRODUCT_TYPES, clean_loan_book
from ds_helpers.runlog import list_sink, log_stage
from ds_helpers.tracking import STANDARD_TAG_KEYS, log_eval_plots, log_importance_plot, standard_tags


def test_clean_loan_book_matches_wrangler_steps():
    df = pd.DataFrame(
        {
            "loan_id": ["L1", "L2", "L2", "L3", "L4"],
            "employment_type": ["Salaried ", "SALARIED", "SALARIED", "Self-Employed", "retired"],
            "annual_income": [50_000.0, np.nan, np.nan, 70_000.0, 90_000.0],
            "product_type": ["card", "auto", "auto", "mortgage", "personal"],
        }
    )
    out = clean_loan_book(df)
    assert out["loan_id"].duplicated().sum() == 0
    assert sorted(out["employment_type"].unique()) == ["retired", "salaried", "self_employed"]
    assert out["annual_income"].isna().sum() == 0
    assert out.loc[out["loan_id"] == "L2", "annual_income"].item() == 70_000.0  # median of 50k, 70k, 90k
    for product in PRODUCT_TYPES:
        assert f"product_type_{product}" in out.columns
    assert out["product_type"].tolist() == ["card", "auto", "mortgage", "personal"]


def test_standard_tags_have_exactly_the_five_keys(monkeypatch):
    monkeypatch.delenv("GIT_COMMIT", raising=False)
    tags = standard_tags("nsoukoff", "training demo", 3, "raw")
    assert tuple(tags) == STANDARD_TAG_KEYS
    assert tags["git_commit"] == "n/a" and tags["data_version"] == "3"


def test_log_stage_builds_record_with_notebook_and_live_flag():
    rows = []
    record = log_stage("clean", 1234, 2.34567, list_sink(rows), run_id="r1", notebook="nb_ds_02", live=False)
    assert rows == [record]
    assert record["rows"] == 1234 and record["seconds"] == 2.346 and record["run_id"] == "r1"
    assert record["notebook"] == "nb_ds_02" and record["live"] is False
    assert "logged_at" in record
    assert log_stage("x", 1, 0.1, list_sink([]))["live"] is True


def _fake_mlflow(monkeypatch):
    logged = []
    fake = types.SimpleNamespace(log_figure=lambda fig, name: logged.append(name))
    monkeypatch.setitem(sys.modules, "mlflow", fake)
    return logged


def test_log_eval_plots_logs_roc_and_calibration_figures(monkeypatch):
    logged = _fake_mlflow(monkeypatch)
    rng = np.random.default_rng(4)
    y = rng.integers(0, 2, 500)
    log_eval_plots(y, np.clip(0.3 * y + 0.4 * rng.random(500), 0, 1), prefix="lr_")
    assert logged == ["lr_roc_test.png", "lr_calibration_test.png"]


def test_log_importance_plot_logs_named_artifact(monkeypatch):
    logged = _fake_mlflow(monkeypatch)
    log_importance_plot(["a", "b", "c"], [3.0, 1.0, 2.0], "importance", "imp.png")
    assert logged == ["imp.png"]
