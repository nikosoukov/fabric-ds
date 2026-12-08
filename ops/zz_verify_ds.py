# %%
import json
import time

import mlflow
from mlflow import MlflowClient
from mlflow.models import get_model_info
from pyspark.sql import SparkSession, functions as F

from ds_helpers.drift import drift_status, psi_from_edges
from ds_helpers.features import MODEL_INPUT_COLS

mlflow.autolog(disable=True)
spark = SparkSession.builder.getOrCreate()
client = MlflowClient()
EXPERIMENT = "exp_ds_credit_risk"
MODEL = "ml_ds_credit_risk_pd"
STANDARD_TAGS = ("owner", "purpose", "data_version", "git_commit", "feature_set")
VERSION_TAGS = ("validation_status", "owner", "intended_use", "training_table")
# live-path budget in seconds (the deck's minutes), and the first stage each notebook logs
BUDGET = {"nb_ds_01_spark_ml": 420, "nb_ds_02_data_wrangler": 360, "nb_ds_03_mlflow_registry": 480, "nb_ds_04_automl_synapseml": 360, "nb_ds_05_batch_scoring": 360}
FIRST_STAGE = {"nb_ds_01_spark_ml": "read_loan_book", "nb_ds_02_data_wrangler": "sample_and_profile", "nb_ds_03_mlflow_registry": "list_runs",
               "nb_ds_04_automl_synapseml": "read_features_and_split", "nb_ds_05_batch_scoring": "look_up_model_version"}
checks = []


def check(name):
    """Register a check. A failing assertion or an exception becomes a failed entry; it never stops the other checks."""
    def wrap(fn):
        try:
            detail = fn()
            checks.append({"name": name, "ok": True, "detail": str(detail)})
        except Exception as exc:
            checks.append({"name": name, "ok": False, "detail": f"{type(exc).__name__}: {str(exc)[:300]}"})
        return fn
    return wrap


# %% [markdown]
# > **SYNTHETIC DATA · for training only · no OSFI or OCA data**
#
# # Verify · acceptance checks for Part I (ops notebook, not part of the demo)
#
# This notebook is run by `python -m deploy verify`. It checks, inside Fabric and against the live data, MLflow and the SQL analytics endpoint, every
# acceptance criterion of the five demos, and saves the outcome as `Files/verify/latest.json` in `lh_ds`. A failed check never stops the others, so one run
# reports everything that is wrong.

# %% [markdown]
# ### Data: row counts and quality
# `ds.loan_book` holds 500,000 loans. `ds.loan_features` is the cleaned table: no duplicate rows, exactly four employment labels, no missing income, and
# **every model input stored as a double** (the model signature requires it).

# %% tags=["checkpoint"]
@check("loan_book_rows")
def _():
    rows = spark.table("ds.loan_book").count()
    assert rows == 500_000, rows
    return rows


@check("loan_features_clean")
def _():
    df = spark.table("ds.loan_features")
    rows = df.count()
    expected = spark.table("ds.loan_book").dropDuplicates().count()
    employment = df.select("employment_type").distinct().count()
    missing = df.filter(F.col("annual_income").isNull()).count()
    assert rows == expected, f"{rows} rows, expected {expected} after removing duplicates"
    assert employment == 4, f"{employment} employment_type values"
    assert missing == 0, f"{missing} missing annual_income"
    return f"{rows} rows, 0 duplicates, 4 employment values, 0 missing income"


@check("model_inputs_are_doubles")
def _():
    types = dict(spark.table("ds.loan_features").dtypes)
    wrong = {c: types.get(c) for c in MODEL_INPUT_COLS if types.get(c) != "double"}
    assert not wrong, wrong
    return f"all {len(MODEL_INPUT_COLS)} model inputs are doubles"


# %% [markdown]
# ### Experiment: the named runs, their tags and their metrics
# Demo 1 to 4 each log named runs with the five standard tags. We check the **baseline AUC band** (0.70 to 0.85), that **cleaning beat the baseline**, that the **LightGBM
# challenger beat the logistic-regression candidate**, and that **every probability is calibrated** (gap at most 0.005).

# %% tags=["checkpoint"]
runs = mlflow.search_runs(experiment_names=[EXPERIMENT], order_by=["attributes.start_time DESC"])
runs = runs[runs["status"] == "FINISHED"]


def latest(run_name):
    rows = runs[runs["tags.mlflow.runName"] == run_name]
    assert len(rows) > 0, f"no finished run named {run_name}"
    return rows.iloc[0]


@check("named_runs_have_standard_tags")
def _():
    names = ["lr_baseline_raw", "lr_wrangled", "automl_flaml_120s", "lgbm_synapseml_full"]
    for name in names:
        row = latest(name)
        missing = [t for t in STANDARD_TAGS if not isinstance(row.get(f"tags.{t}"), str)]
        assert not missing, f"{name} lacks tags {missing}"
    return f"{len(names)} runs carry the 5 standard tags"


@check("baseline_auc_in_band")
def _():
    auc = float(latest("lr_baseline_raw")["metrics.test_auc"])
    assert 0.70 <= auc <= 0.85, auc
    return f"lr_baseline_raw test AUC {auc:.4f}"


@check("wrangled_beats_baseline")
def _():
    base, wrangled = float(latest("lr_baseline_raw")["metrics.test_auc"]), float(latest("lr_wrangled")["metrics.test_auc"])
    assert wrangled > base, (wrangled, base)
    return f"lr_wrangled {wrangled:.4f} > lr_baseline_raw {base:.4f} (lift {wrangled - base:+.4f})"


@check("lightgbm_beats_logistic_regression")
def _():
    wrangled, lgbm = float(latest("lr_wrangled")["metrics.test_auc"]), float(latest("lgbm_synapseml_full")["metrics.test_auc"])
    assert lgbm >= wrangled + 0.02, (lgbm, wrangled)
    return f"lgbm_synapseml_full {lgbm:.4f} vs lr_wrangled {wrangled:.4f} (gain {lgbm - wrangled:+.4f})"


@check("runs_are_calibrated")
def _():
    gaps = {n: float(latest(n)["metrics.test_calibration_gap"]) for n in ("lr_baseline_raw", "lr_wrangled", "lgbm_synapseml_full")}
    assert all(g <= 0.005 for g in gaps.values()), gaps
    return {n: round(g, 5) for n, g in gaps.items()}


@check("automl_trials_nested")
def _():
    parent = latest("automl_flaml_120s")
    nested_runs = mlflow.search_runs(experiment_names=[EXPERIMENT], filter_string=f"tags.mlflow.parentRunId = '{parent['run_id']}'")
    assert len(nested_runs) >= 1, "AutoML logged no nested trials"
    return f"{len(nested_runs)} nested AutoML trials"


# %% [markdown]
# ### Registry: exactly two versions, with the right status, signature and flavour
# Version 1 is the **candidate** (Spark ML), version 2 the **challenger** (LightGBM flavour, which `PREDICT` scores). No third version may exist, and neither version may have been
# promoted.

# %% tags=["checkpoint"]
@check("exactly_two_model_versions")
def _():
    versions = sorted(int(v.version) for v in client.search_model_versions(f"name = '{MODEL}'"))
    assert versions == [1, 2], versions
    return versions


@check("v1_candidate_documented")
def _():
    v1 = client.get_model_version(MODEL, "1")
    missing = [t for t in VERSION_TAGS if t not in v1.tags]
    assert not missing, missing
    assert v1.tags["validation_status"] == "candidate", v1.tags["validation_status"]
    info = get_model_info(f"runs:/{v1.run_id}/model")
    assert info.signature is not None and "spark" in info.flavors
    run_tags = client.get_run(v1.run_id).data.tags
    assert "data_version" in run_tags and "git_commit" in run_tags
    artifacts = {a.path for a in client.list_artifacts(v1.run_id)}
    assert {"model_card.md", "pd_reference_edges.json"} <= artifacts, artifacts
    return "candidate, Spark flavour, signature, 4 tags, run has data_version and git_commit, model card and PD reference saved"


@check("v2_challenger_scoreable")
def _():
    v2 = client.get_model_version(MODEL, "2")
    missing = [t for t in VERSION_TAGS if t not in v2.tags]
    assert not missing, missing
    assert v2.tags["validation_status"] == "challenger", v2.tags["validation_status"]
    info = get_model_info(f"runs:/{v2.run_id}/model")
    assert info.signature is not None and "lightgbm" in info.flavors, list(info.flavors)
    artifacts = {a.path for a in client.list_artifacts(v2.run_id)}
    assert {"model_card.md", "pd_reference_edges.json"} <= artifacts, artifacts
    return "challenger, LightGBM flavour, signature, 4 tags, model card and PD reference saved"


@check("v2_beats_v1_out_of_time")
def _():
    a1 = client.get_run(client.get_model_version(MODEL, "1").run_id).data.metrics["test_auc"]
    a2 = client.get_run(client.get_model_version(MODEL, "2").run_id).data.metrics["test_auc"]
    assert a2 > a1, (a2, a1)
    return f"v2 {a2:.4f} > v1 {a1:.4f}"


# %% [markdown]
# ### Scoring: lineage, idempotency, calibration, drift
# `ds.loan_scores` must hold one row per loan, every row must name its model, version, score date and run, and the table must carry **a single scoring run** for the score date
# (the pipeline run replaced the notebook's rows instead of adding to them). The PD must be calibrated, and the drift check must land in **ok or warn**.

# %% tags=["checkpoint"]
scores = spark.table("ds.loan_scores")
score_date = "2025-12-31"


@check("loan_scores_row_count_matches_features")
def _():
    n_scores = scores.filter(F.col("score_date") == score_date).count()
    n_features = spark.table("ds.loan_features").count()
    assert n_scores == n_features, (n_scores, n_features)
    return f"{n_scores} scored loans = {n_features} feature rows"


@check("loan_scores_single_run_and_lineage")
def _():
    day = scores.filter(F.col("score_date") == score_date)
    runs_n = day.select("scoring_run_id").distinct().count()
    nulls = day.filter(F.col("model_name").isNull() | F.col("model_version").isNull() | F.col("scoring_run_id").isNull()).count()
    versions = [r[0] for r in day.select("model_version").distinct().collect()]
    assert runs_n == 1, f"{runs_n} scoring runs share score_date {score_date}"
    assert nulls == 0 and versions == [2], (nulls, versions)
    return "one scoring run, model v2 on every row, no null lineage columns"


@check("loan_scores_are_probabilities_and_calibrated")
def _():
    row = scores.filter(F.col("score_date") == score_date).agg(
        F.min("pd_score").alias("lo"), F.max("pd_score").alias("hi"), F.avg("pd_score").alias("mean"), F.avg("observed_default").alias("obs"),
        F.countDistinct("pd_score").alias("distinct"),
    ).first()
    gap = abs(row["mean"] - row["obs"])
    assert 0.0 <= row["lo"] and row["hi"] <= 1.0 and row["distinct"] > 1000, row.asDict()
    assert gap <= 0.005, gap
    return f"mean PD {row['mean']:.4f} vs observed {row['obs']:.4f} (gap {gap:.4f}), {row['distinct']} distinct scores"


@check("drift_status_ok_or_warn")
def _():
    v2 = client.get_model_version(MODEL, "2")
    edges = mlflow.artifacts.load_dict(f"runs:/{v2.run_id}/pd_reference_edges.json")["edges"]
    cohort = (
        scores.filter(F.col("score_date") == score_date)
        .filter(F.col("origination_date") > F.add_months(F.lit(score_date).cast("date"), -12))
        .select("pd_score").toPandas()["pd_score"]
    )
    value = psi_from_edges(edges, cohort)
    status = drift_status(value)
    assert status in ("ok", "warn"), (status, value)
    return f"PSI {value:.4f} ({status}) on {len(cohort):,} loans from the last 12 months"


# The SQL analytics endpoint is checked by `python -m deploy verify` itself, with real T-SQL from the client (see deploy/sqlendpoint.py).

# %% [markdown]
# ### Timing: did each live path fit the deck's time budget?
# `ds.run_log` records every stage with a `live` flag (pre-runs and "going deeper" cells are `live = false`). For each notebook we sum the **live** seconds of its **latest run** and compare
# them with the minutes the deck allots. A notebook over budget is reported as a failure: cut a step rather than overrun.

# %% tags=["checkpoint"]
log = spark.table("ds.run_log").toPandas().sort_values("logged_at")


@check("live_path_within_budget")
def _():
    report, over = {}, []
    for notebook, budget in BUDGET.items():
        rows = log[log["notebook"] == notebook]
        starts = rows[rows["stage"] == FIRST_STAGE[notebook]]["logged_at"]
        assert len(starts) > 0, f"{notebook} has no run in ds.run_log"
        latest_run = rows[rows["logged_at"] >= starts.max()]
        seconds = float(latest_run[latest_run["live"]]["seconds"].sum())
        report[notebook] = round(seconds)
        if seconds > budget:
            over.append(f"{notebook} {seconds:.0f} s > {budget} s")
    assert not over, over
    return {**report, "budget_seconds": BUDGET}


# %% [markdown]
# ### Write the result
# The deploy reads this file through OneLake. The notebook itself does not fail when a check fails: the deploy prints every check and returns a non-zero exit code.

# %% tags=["checkpoint"]
result = {"ok": all(c["ok"] for c in checks), "checks": checks, "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
notebookutils.fs.put("Files/verify/latest.json", json.dumps(result, indent=2), True)
for c in checks:
    print(("ok   " if c["ok"] else "FAIL ") + c["name"] + ": " + c["detail"])
print(f"{sum(c['ok'] for c in checks)}/{len(checks)} checks passed")
