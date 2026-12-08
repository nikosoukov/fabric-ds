# %%
import json
import time
import uuid

import matplotlib.pyplot as plt
import mlflow
import pandas as pd
from mlflow import MlflowClient
from pyspark.sql import SparkSession, functions as F
from synapse.ml.predict import MLFlowTransformer

from ds_helpers.drift import drift_status, psi_from_edges
from ds_helpers.features import MODEL_INPUT_COLS
from ds_helpers.metrics import calibration_gap
from ds_helpers.runlog import log_stage, spark_sink

mlflow.set_experiment("exp_ds_credit_risk")  # scoring runs are not logged here, but the experiment must never be auto-created under another name
mlflow.autolog(disable=True)
NOTEBOOK = "nb_ds_05_batch_scoring"
client = MlflowClient()
spark = SparkSession.builder.getOrCreate()
run_sink = spark_sink(spark, "ds.run_log")

# %% [markdown]
# > **SYNTHETIC DATA · for training only · no OSFI or OCA data**
#
# # Demo 5 · Batch scoring
#
# ### Where this fits
# **Part I, Demo 5 of 5 (about 6 minutes).** A model only creates value when it **scores the portfolio**. Fabric features on show: **PREDICT** (scalable batch
# scoring of a registered model version, with the guided **"Apply this model" wizard**), **Delta tables** as the output, the **SQL analytics endpoint**, and a **pipeline**
# that runs the notebook on a schedule and raises an alert. Previous: `nb_ds_04_automl_synapseml`. This is the last notebook of Part I.
#
# ### The question
# **Can we score every loan with an explicitly chosen model version, write the results so that a re-run is always safe, and notice when the portfolio drifts away
# from what the model was built on?** Four habits make scoring trustworthy: an **explicit model version**, **lineage columns** on every row, an **idempotent write**
# (running twice never duplicates), and a **drift check** that compares today's scores with the model's development sample.

# %% [markdown]
# > **Presenter cue** · **Say:** "Scoring is just another Delta table. That is why BI and reconciliation work the same way as Tuesday."
#
# ## Live path
# ### Parameters
# Tagged **parameters**, so the pipeline `pl_ds_monthly_scoring` can pass the model version and the score date. The model version is **explicit**: we never score with
# "latest". `simulate_drift` shifts the monitored scores so you can show the drift alert; it is off by default.

# %% tags=["parameters"]
model_name = "ml_ds_credit_risk_pd"
model_version = 2
score_date = "2025-12-31"
features_table = "ds.loan_features"
scores_table = "ds.loan_scores"
simulate_drift = False
drift_cohort_months = 12

# %% [markdown]
# ### Step 1 · Which model version are we about to apply?
# Look up the version in the registry and print what the registry knows about it: its **validation status** and the **run and data** it came from. Scoring with
# an explicit version means this line, and the version stored on every score row, always tell the same story. **How to read the output:** version 2 is a
# **challenger**, so the scores are "challenger scores": useful for monitoring and comparison, not an approved production decision.

# %%
t0 = time.time()
info = client.get_model_version(model_name, str(model_version))
source_run = client.get_run(info.run_id)
print(f"scoring with {model_name} v{model_version} · validation_status = {info.tags.get('validation_status')}")
print(f"source run {info.run_id} ({source_run.data.tags.get('mlflow.runName')}) · trained on {info.tags.get('training_table')}")
log_stage("look_up_model_version", 1, time.time() - t0, run_sink, run_id=info.run_id, notebook=NOTEBOOK)

# %% [markdown]
# ### Step 2 · Score the whole loan book with PREDICT
# `MLFlowTransformer` is the code form of **PREDICT**. We give it the **input columns** (the model's 17 inputs, which are columns of `ds.loan_features` exactly as the model's
# **signature** declares them), the **name of the output column**, and the **model name and version**. It loads the registered model and scores every row **in
# parallel on Spark**. We then add the **lineage columns**: model name, model version, score date and a unique **scoring run ID**, and a **risk band** from fixed PD cut-offs
# (A below 1 %, B below 2 %, C below 4 %, D below 8 %, E 8 % or more). **How to read the output:** `pd_score` should be a probability between 0 and 1, averaging
# about the 3 % default rate, with many distinct values (a model that returned only 0 and 1 would be returning classes, not PDs).

# %%
t1 = time.time()
features_df = spark.table(features_table)
missing_inputs = [c for c in MODEL_INPUT_COLS if c not in features_df.columns]
assert not missing_inputs, f"{features_table} lacks model inputs: {missing_inputs}"

scorer = MLFlowTransformer(inputCols=MODEL_INPUT_COLS, outputCol="pd_score", modelName=model_name, modelVersion=model_version)
scoring_run_id = uuid.uuid4().hex
scored = (
    scorer.transform(features_df)
    .select(
        "loan_id", "customer_id", "province", "product_type", "origination_date", "pd_score",
        F.when(F.col("pd_score") < 0.01, "A").when(F.col("pd_score") < 0.02, "B").when(F.col("pd_score") < 0.04, "C")
        .when(F.col("pd_score") < 0.08, "D").otherwise("E").alias("risk_band"),
        F.lit(model_name).alias("model_name"), F.lit(model_version).alias("model_version"),
        F.lit(score_date).alias("score_date"), F.lit(scoring_run_id).alias("scoring_run_id"),
        F.col("default_12m").alias("observed_default"),
    )
    .cache()
)
rows_scored = scored.count()
summary = scored.agg(F.min("pd_score").alias("min"), F.avg("pd_score").alias("mean"), F.max("pd_score").alias("max"), F.countDistinct("pd_score").alias("distinct")).first().asDict()
print(f"scored {rows_scored:,} loans with {model_name} v{model_version} · pd_score {summary}")
log_stage("score_with_predict", rows_scored, time.time() - t1, run_sink, run_id=scoring_run_id, notebook=NOTEBOOK)

# %% [markdown]
# > **Presenter cue** · **Do (in the Fabric UI):** open the ML model item `ml_ds_credit_risk_pd`, version 2, choose **Apply this version → Apply this model in wizard**,
# > and walk the steps: select `ds.loan_features` as the input table, see the **columns map automatically because their names match the signature**, name an output table, and
# > **look at the generated notebook code** (then cancel, or create a throwaway). **Say:** "The wizard writes the same few lines of PREDICT code we just ran."
#
# ### Step 3 · Write the scores safely: a re-run replaces, never duplicates
# The scores are written to the Delta table `ds.loan_scores`, **partitioned by `score_date`**, with **`replaceWhere`**: the write replaces only the rows for *this* score
# date. We deliberately **write twice** and count the rows after each write. **How to read the output:** the two counts must be identical. Without `replaceWhere`, the second
# write would double the table, which is the classic way a scheduled job silently corrupts a report.

# %%
t2 = time.time()


def write_scores():
    writer = scored.write.format("delta").partitionBy("score_date")
    if spark.catalog.tableExists(scores_table):
        writer.mode("overwrite").option("replaceWhere", f"score_date = '{score_date}'").saveAsTable(scores_table)
    else:
        writer.mode("overwrite").saveAsTable(scores_table)
    return spark.table(scores_table).filter(F.col("score_date") == score_date).count()


rows_after_first_write = write_scores()
rows_after_second_write = write_scores()
print(f"rows for score_date {score_date}: after the first write {rows_after_first_write:,} · after the second write {rows_after_second_write:,}")
assert rows_after_first_write == rows_after_second_write == rows_scored, "a re-run must replace the rows, never duplicate them"
log_stage("write_scores_twice", rows_scored, time.time() - t2, run_sink, run_id=scoring_run_id, notebook=NOTEBOOK)

# %% [markdown]
# ### Step 4 · What did the model say? Scores by province and risk band
# The table shows, for each province and risk band, the number of loans, the average predicted PD and the **observed default rate** (this is a back-test, so we know the
# outcome). **How to read the output:** within a band the predicted and observed rates should be close, and the observed rate should rise from band A to band E. The same query runs
# in the **SQL analytics endpoint** for T-SQL users and in **Power BI with Direct Lake**, because the scores are just a Delta table.
#
# ```sql
# -- run this in the lh_ds SQL analytics endpoint
# SELECT province, risk_band, COUNT(*) AS loans, AVG(pd_score) AS mean_pd, AVG(CAST(observed_default AS float)) AS observed_rate
# FROM ds.loan_scores
# WHERE score_date = '2025-12-31'
# GROUP BY province, risk_band
# ORDER BY province, risk_band;
# ```

# %%
scores = spark.table(scores_table).filter(F.col("score_date") == score_date)
by_band = (
    scores.groupBy("risk_band")
    .agg(F.count(F.lit(1)).alias("loans"), F.avg("pd_score").alias("mean_pd"), F.avg("observed_default").alias("observed_rate"))
    .orderBy("risk_band")
    .toPandas()
)
display(by_band)
display(
    scores.groupBy("province", "risk_band")
    .agg(F.count(F.lit(1)).alias("loans"), F.avg("pd_score").alias("mean_pd"), F.avg("observed_default").alias("observed_rate"))
    .orderBy("province", "risk_band")
)
fig, ax = plt.subplots(figsize=(6, 3))
ax.bar(by_band["risk_band"], by_band["loans"])
ax.set_ylabel("loans")
ax.set_title(f"Loans by risk band · {model_name} v{model_version} · {score_date}")
plt.show()

# %% [markdown]
# ### Step 5 · Are the probabilities still honest? Calibration across the book
# A PD is only useful if the **average prediction matches the observed default rate**. We compare them over all scored loans. **How to read the output:** the gap should be
# tiny (the checkpoint requires at most half a percentage point).

# %%
overall = scores.agg(F.avg("pd_score").alias("mean_pd"), F.avg("observed_default").alias("observed")).first()
book_gap = calibration_gap([overall["observed"]], [overall["mean_pd"]])
print(f"mean predicted PD {overall['mean_pd']:.4f} · observed default rate {overall['observed']:.4f} · calibration gap {book_gap:.4f}")

# %% [markdown]
# ### Step 6 · Has the portfolio drifted? A population stability check
# The **population stability index (PSI)** compares the distribution of today's scores with the distribution the model was **developed** on. When the model was registered we saved the
# **decile edges of its scores on the training loans** (`pd_reference_edges.json`). We now look at the **newest loans** (originated in the last `drift_cohort_months` months before the
# score date), because that is where new behaviour would show first, and compute the PSI of their scores against those edges. The rule of thumb: **below 0.10 is stable (`ok`), 0.10 to
# 0.25 deserves attention (`warn`), above 0.25 is a significant shift (`fail`)**. A `fail` would route the pipeline to the alert. **How to read the output:** the PSI and its status.
# This synthetic book has a mild, deliberate drift in credit scores and utilisation after 2021, so the newest loans should show a small but visible shift.

# %%
t3 = time.time()
reference = mlflow.artifacts.load_dict(f"runs:/{info.run_id}/pd_reference_edges.json")
cohort = (
    scores.filter(F.col("origination_date") > F.add_months(F.lit(score_date).cast("date"), -drift_cohort_months))
    .select("pd_score")
    .toPandas()["pd_score"]
)
if simulate_drift:
    cohort = cohort * 1.8  # a deliberate shift, to show the alert path
psi_value = psi_from_edges(reference["edges"], cohort)
status = drift_status(psi_value)
print(f"drift cohort: {len(cohort):,} loans originated in the last {drift_cohort_months} months · PSI {psi_value:.4f} · status {status.upper()}" + (" (simulated shift)" if simulate_drift else ""))
log_stage("drift_check", len(cohort), time.time() - t3, run_sink, run_id=scoring_run_id, notebook=NOTEBOOK)

# %% [markdown]
# > **Presenter cue** · **Say:** "Store the model version and the score date with every score, write with replaceWhere so a rerun replaces, and watch the score distribution month over month."
# > **Do:** show the saved table in the lakehouse, then open the pipeline `pl_ds_monthly_scoring` and show the schedule (show it, do not wait for it) and the alert branch.
#
# ### Checkpoint · is this scoring run trustworthy?
# **If one of these fails, stop and fix it here.** Every row must carry its lineage, the scores must be real probabilities, a re-run must not have changed the row count, the book must be
# calibrated, and the drift check must have produced a status (ok or warn on normal data; `fail` only when you simulate drift).

# %% tags=["checkpoint"]
lineage_nulls = scores.filter(
    F.col("model_name").isNull() | F.col("model_version").isNull() | F.col("score_date").isNull() | F.col("scoring_run_id").isNull()
).count()
assert lineage_nulls == 0, f"{lineage_nulls} rows lack lineage columns"
assert summary["min"] >= 0.0 and summary["max"] <= 1.0 and summary["distinct"] > 1000, f"pd_score does not look like a probability: {summary}"
assert rows_after_first_write == rows_after_second_write, "re-run changed the row count"
assert spark.table(scores_table).filter(F.col("score_date") == score_date).select("scoring_run_id").distinct().count() == 1, "rows from more than one run for this score_date"
assert book_gap <= 0.005, f"calibration gap {book_gap:.4f} is above 0.005"
if simulate_drift:
    assert status == "fail", f"simulated drift should trip the alert, got {status}"
else:
    assert status in ("ok", "warn"), f"unexpected drift status {status} (PSI {psi_value:.3f}): check the drift cohort"
print(f"lineage complete · pd_score is a probability ({summary['distinct']:,} distinct values) · re-run safe ({rows_after_second_write:,} rows) · calibrated · drift status {status} (PSI {psi_value:.3f})")

# %% [markdown]
# ## Going deeper (not run live)
# ### Does the drift show up gradually? PSI by origination quarter
# A single PSI number hides the shape. Here is the PSI for each **origination quarter** against the same reference. **How to read the output:** quarters before 2022 should sit near zero and the PSI
# should creep up for the newest vintages, which is what a slow, real-world deterioration looks like. Monitoring this **month over month** is how you catch it early.

# %%
by_quarter = (
    scores.withColumn("quarter", F.date_format(F.date_trunc("quarter", F.col("origination_date")), "yyyy-MM"))
    .select("quarter", "pd_score")
    .toPandas()
)
trend = pd.Series(
    {quarter: psi_from_edges(reference["edges"], frame["pd_score"]) for quarter, frame in by_quarter.groupby("quarter") if len(frame) >= 2000}
).sort_index()
display(trend.rename("psi").to_frame())
fig, ax = plt.subplots(figsize=(7, 3))
ax.plot(trend.index, trend.values, marker="o")
ax.axhline(0.10, linestyle="--", color="orange", label="warn 0.10")
ax.axhline(0.25, linestyle="--", color="red", label="fail 0.25")
ax.set_ylabel("PSI vs development sample")
ax.set_title("Score drift by origination quarter")
ax.tick_params(axis="x", rotation=90)
ax.legend()
plt.show()
log_stage("psi_by_quarter", len(trend), 0.0, run_sink, notebook=NOTEBOOK, live=False)

# %% [markdown]
# ### Hand the result to the pipeline
# The next cell ends the notebook with a **small JSON result**. When this notebook runs inside the pipeline `pl_ds_monthly_scoring`, the pipeline reads `drift_status` from it: on `fail` it takes the
# **alert branch**; otherwise it finishes green. (The alert is a placeholder: sending a Teams or Outlook message needs a connection created once in the workspace.)

# %%
result = {"drift_status": status, "psi": round(psi_value, 6), "rows": int(rows_scored), "score_date": score_date, "model_version": int(model_version), "scoring_run_id": scoring_run_id}
log_stage("notebook_complete", rows_scored, time.time() - t0, run_sink, run_id=scoring_run_id, notebook=NOTEBOOK, live=False)
notebookutils.notebook.exit(json.dumps(result))

# %% [markdown]
# **Best practice shown:** an **explicit model version**, **lineage columns** (model name, version, score date, run ID) on every score, an **idempotent write** with `replaceWhere`, a **calibration check**,
# a **drift check** against the model's development sample, and a **pipeline** with an alert path.
#
# **Next:** this is the end of Part I. The workspace now holds the full path from data to a governed, scored table: `ds.loan_book` → `ds.loan_features` → experiment `exp_ds_credit_risk` → model
# `ml_ds_credit_risk_pd` (v1 candidate, v2 challenger) → `ds.loan_scores`.
