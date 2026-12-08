# %%
import time

import lightgbm as lgb
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from flaml import AutoML
from mlflow import MlflowClient
from mlflow.models import get_model_info, infer_signature
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import SparkSession, functions as F
from synapse.ml.lightgbm import LightGBMClassifier
from synapse.ml.train import ComputeModelStatistics

from ds_helpers.drift import psi_edges
from ds_helpers.features import CODE_COLUMNS, MODEL_INPUT_COLS, NUMERIC_FEATURES
from ds_helpers.metrics import auc_by_group, evaluate_binary
from ds_helpers.model_card import build_model_card, render_model_card_md
from ds_helpers.promotion import promotion_decision
from ds_helpers.registry import register_once
from ds_helpers.runlog import log_stage, spark_sink
from ds_helpers.tracking import log_eval_plots, log_importance_plot, standard_tags

mlflow.set_experiment("exp_ds_credit_risk")  # set BEFORE any run starts, or Fabric creates a stray experiment named after the notebook
mlflow.autolog(disable=True)
SEED = 20261022
OWNER = "ds-demo"
NOTEBOOK = "nb_ds_04_automl_synapseml"
MODEL_NAME = "ml_ds_credit_risk_pd"
client = MlflowClient()
spark = SparkSession.builder.getOrCreate()
run_sink = spark_sink(spark, "ds.run_log")

# %% [markdown]
# > **SYNTHETIC DATA · for training only · no OSFI or OCA data**
#
# # Demo 4 · AutoML and SynapseML
#
# ### Where this fits
# **Part I, Demo 4 of 5 (about 6 minutes live; the AutoML search is pre-run).** We have a defensible **candidate** (version 1, logistic regression). The
# next question every team asks is: **can a more flexible model do better?** Fabric features on show: **AutoML (FLAML)** with a capped time budget, and
# **SynapseML LightGBM**, a **distributed** gradient-boosting model that trains on all 500,000 loans on Spark. Every attempt is logged to the same
# experiment. Previous: `nb_ds_03_mlflow_registry`. Next: `nb_ds_05_batch_scoring`.
#
# ### The question
# **Does a gradient-boosted model beat the logistic-regression candidate, and does it earn the right to be reviewed as a challenger?** Beating it on
# AUC is necessary but not sufficient: a model must also keep its probabilities honest (calibration), hold up across provinces, and pass a
# written rule before anyone calls it a challenger.

# %% [markdown]
# > **Presenter cue** · **Say:** "AutoML tells you how good 'good enough' is in two minutes. Then you decide what to put in production."
#
# ## Live path
# ### Parameters
# `run_automl` lets you skip the 2-minute AutoML search live (its result is already in the experiment from the pre-run). `force_register` exists
# for the rare case where you want an extra version; leave it `False` so a re-run never creates one by accident.

# %% tags=["parameters"]
run_automl = True
automl_time_budget = 120
automl_sample_fraction = 0.2
features_table = "ds.loan_features"
train_cutoff = "2024-01-01"
force_register = False

# %% [markdown]
# ### Step 1 · The same features and the same out-of-time split
# Fair comparisons need identical inputs. We read the cleaned feature table from Demo 2 and split by origination date exactly as before: **train before
# 2024, test from 2024**. **How to read the output:** the row counts should match what you saw in Demo 2.

# %%
t0 = time.time()
CATEGORICAL_COLS = ["province", "product_type", "employment_type", "rate_type"]
AUTOML_COLS = NUMERIC_FEATURES + CATEGORICAL_COLS  # AutoML handles the text categories itself

features_version = int(spark.sql(f"DESCRIBE HISTORY {features_table}").agg(F.max("version")).first()[0])
labeled = spark.table(features_table).withColumn("label", F.col("default_12m").cast("double"))
cutoff = F.lit(train_cutoff).cast("date")
train_df = labeled.filter(F.col("origination_date") < cutoff)
test_df = labeled.filter(F.col("origination_date") >= cutoff)
train_n, test_n = train_df.count(), test_df.count()
print(f"{features_table} v{features_version}: train {train_n:,} rows, out-of-time test {test_n:,} rows")
log_stage("read_features_and_split", train_n + test_n, time.time() - t0, run_sink, notebook=NOTEBOOK)

# %% [markdown]
# ### Step 2 · AutoML as the baseline to beat (pre-run)
# **AutoML** (FLAML) tries several algorithms and settings inside a **time budget**, and logs **every trial** to MLflow as a nested run under one parent run. We
# run it on a **20 % pandas sample** (about 100,000 loans) because AutoML is a fast scouting tool, not a production trainer. The point is not that AutoML
# is magic: it **tells you how good "good enough" is**, quickly. We then review its result like any other model. **How to read the output:** the best algorithm it
# found, the time it really used against the budget, and its out-of-time AUC.

# %%
automl_result = None
if run_automl:
    t_auto = time.time()
    sample_pdf = labeled.sample(withReplacement=False, fraction=automl_sample_fraction, seed=SEED).toPandas()
    for column in CATEGORICAL_COLS:
        sample_pdf[column] = sample_pdf[column].fillna("none").astype("category")
    in_train = (pd.to_datetime(sample_pdf["origination_date"]) < pd.Timestamp(train_cutoff)).to_numpy()
    X, y = sample_pdf[AUTOML_COLS], sample_pdf["default_12m"]
    X_train, y_train, X_test, y_test = X[in_train], y[in_train], X[~in_train], y[~in_train]
    print(f"AutoML sample: {len(X_train):,} train rows, {len(X_test):,} out-of-time test rows")

    estimators = ["lgbm", "xgboost", "rf", "lrl1"]
    run_label = f"automl_flaml_{automl_time_budget}s"
    with mlflow.start_run(run_name=run_label) as parent:
        automl = AutoML()
        t_fit = time.time()
        automl.fit(
            X_train, y_train, task="classification", metric="roc_auc", time_budget=automl_time_budget, seed=SEED,
            estimator_list=estimators, mlflow_logging=True, mlflow_exp_name="exp_ds_credit_risk", log_file_name="",
        )
        fit_seconds = time.time() - t_fit
        proba = automl.predict_proba(X_test)[:, 1]
        automl_metrics = evaluate_binary(y_test, proba)
        mlflow.set_tags(standard_tags(OWNER, "demo 4: flaml automl, capped time budget", features_version, feature_set="wrangled_v1"))
        mlflow.set_tag("training_table", f"{features_table}@v{features_version}")
        mlflow.log_params({
            "time_budget": automl_time_budget, "estimator_list": ",".join(estimators), "sample_fraction": automl_sample_fraction,
            "best_estimator": automl.best_estimator, "train_cutoff": train_cutoff, "seed": SEED,
        })
        mlflow.log_metrics({f"test_{key}": value for key, value in automl_metrics.items()})
        mlflow.log_metrics({"fit_seconds": fit_seconds})
    automl_result = {"run": run_label, "best_estimator": automl.best_estimator, "auc": automl_metrics["auc"], "fit_seconds": fit_seconds}
    print(f"{run_label}: best {automl.best_estimator} · used {fit_seconds:.0f} s of {automl_time_budget} s · out-of-time AUC {automl_metrics['auc']:.4f}")
    log_stage("automl_prerun", len(X), time.time() - t_auto, run_sink, run_id=parent.info.run_id, notebook=NOTEBOOK, live=False)
else:
    print("run_automl is False: using the pre-run AutoML result already stored in the experiment")

# %% [markdown]
# ### Step 3 · Distributed LightGBM with SynapseML on all the data
# **SynapseML** is an open-source library built into Fabric Spark. `LightGBMClassifier` trains a gradient-boosted tree model **distributed over the
# cluster**, on all 400,000 training loans. Its input is the **17 model inputs** prepared in Demo 2: 13 numeric features and 4 **fixed integer codes** for the
# categorical columns, which LightGBM treats as categories (`categoricalSlotNames`). Because the table already holds exactly what the model needs, **there is
# no preprocessing to repeat at scoring time**. Trees can learn **interactions** that a logistic regression cannot, such as "high debt-to-income is only
# dangerous when the credit score is also low". We do **not** set `isUnbalance`: re-weighting the rare class would distort the probabilities, and this model's
# output is a PD. **How to read the output:** the table from `ComputeModelStatistics` shows classification statistics, and a reminder that **accuracy flatters
# a model on rare events**; the next step judges it with the right metrics.

# %%
t1 = time.time()
assembler = VectorAssembler(inputCols=MODEL_INPUT_COLS, outputCol="features", handleInvalid="keep")  # keep: LightGBM handles missing values itself
lgbm = LightGBMClassifier(
    objective="binary", featuresCol="features", labelCol="label", numLeaves=31, learningRate=0.05,
    numIterations=300, seed=SEED, dataTransferMode="bulk", categoricalSlotNames=CODE_COLUMNS,
)
lgbm_model = Pipeline(stages=[assembler, lgbm]).fit(train_df)
scored_test = lgbm_model.transform(test_df)
stats = ComputeModelStatistics(evaluationMetric="classification", labelCol="label", scoredLabelsCol="prediction").transform(scored_test)
display(stats)
lgbm_seconds = time.time() - t1
print(f"LightGBM trained on {train_n:,} loans in {lgbm_seconds:.0f} s")
log_stage("fit_lightgbm_synapseml", train_n, lgbm_seconds, run_sink, notebook=NOTEBOOK)

# %% [markdown]
# ### Step 4 · Judge it the right way: out-of-time AUC, KS and calibration
# Now the metrics that matter for a rare event, on the **out-of-time test loans**. We also compute the **AUC inside each province**: a model that is better
# overall but worse in a region is not a clean win. **How to read the output:** compare `auc` and `ks` with version 1; the `calibration_gap` should stay tiny.

# %%
t2 = time.time()


def score_frame(model, frame):
    return (
        model.transform(frame)
        .select("label", "province", F.year("origination_date").alias("vintage"), vector_to_array(F.col("probability"))[1].alias("pd_score"))
        .toPandas()
    )


lgbm_scores = score_frame(lgbm_model, test_df)
lgbm_metrics = evaluate_binary(lgbm_scores["label"], lgbm_scores["pd_score"])
lgbm_by_province = auc_by_group(lgbm_scores["label"], lgbm_scores["pd_score"], lgbm_scores["province"])
print({key: round(value, 4) if isinstance(value, float) else value for key, value in lgbm_metrics.items()})
print("AUC by province:", {key: round(value, 3) for key, value in lgbm_by_province.items()})
log_stage("evaluate_lightgbm", test_n, time.time() - t2, run_sink, notebook=NOTEBOOK)

# %% [markdown]
# ### Step 5 · Package the model so PREDICT can score it, and log the run
# Demo 5 applies this model with **`PREDICT`**, Fabric's scalable batch-scoring function. In our tests `PREDICT` scores the **LightGBM** model flavour
# and returns real probabilities, so we take the **native LightGBM booster** out of the fitted SynapseML model (it is the same model, trained distributed)
# and log it with `mlflow.lightgbm`. Before we trust it, we **prove the booster gives the same probabilities as the Spark model** on a sample of loans.
# The run `lgbm_synapseml_full` carries the same five standard tags as every other run, a **feature importance** chart (which inputs the model leaned on:
# a reviewer's first question), and a **signature** over the 17 inputs. **How to read the output:** `parity max abs diff` should be about zero, and the
# top features should be the credit-risk drivers we planted in the data.

# %%
t3 = time.time()
booster = lgb.Booster(model_str=lgbm_model.stages[-1].getNativeModel())
sample_scored = lgbm_model.transform(test_df.limit(2000)).select(*MODEL_INPUT_COLS, vector_to_array(F.col("probability"))[1].alias("spark_pd")).toPandas()
booster_pd = booster.predict(sample_scored[MODEL_INPUT_COLS])
parity_max_abs_diff = float(np.max(np.abs(booster_pd - sample_scored["spark_pd"].to_numpy())))
print(f"parity max abs diff between the booster and the Spark model on {len(sample_scored):,} loans: {parity_max_abs_diff:.2e}")
assert parity_max_abs_diff < 1e-6, "the extracted booster does not reproduce the Spark model"

feature_names = list(MODEL_INPUT_COLS)
importances = [float(v) for v in booster.feature_importance(importance_type="gain")]
signature = infer_signature(sample_scored[MODEL_INPUT_COLS].head(5), booster_pd[:5])
with mlflow.start_run(run_name="lgbm_synapseml_full") as run:
    lgbm_run_id = run.info.run_id
    mlflow.set_tags(standard_tags(OWNER, "demo 4: synapseml lightgbm, full data", features_version, feature_set="wrangled_v1"))
    mlflow.set_tag("training_table", f"{features_table}@v{features_version}")
    mlflow.log_params({
        "objective": "binary", "numLeaves": 31, "learningRate": 0.05, "numIterations": 300, "isUnbalance": False,
        "categorical_inputs": ",".join(CODE_COLUMNS), "train_cutoff": train_cutoff, "seed": SEED,
    })
    mlflow.log_metrics({f"test_{key}": value for key, value in lgbm_metrics.items()})
    mlflow.log_metrics({"fit_seconds": lgbm_seconds, "booster_parity_max_abs_diff": parity_max_abs_diff})
    log_eval_plots(lgbm_scores["label"], lgbm_scores["pd_score"])
    log_importance_plot(feature_names, importances, "LightGBM feature importance (gain)", "lgbm_feature_importance.png")
    mlflow.lightgbm.log_model(booster, artifact_path="model", signature=signature)
top = sorted(zip(feature_names, importances), key=lambda pair: -pair[1])[:6]
print(f"logged run 'lgbm_synapseml_full' · run_id {lgbm_run_id} · flavour: lightgbm")
print("top features:", [(name, round(value)) for name, value in top])
log_stage("log_run_lgbm_synapseml_full", test_n, time.time() - t3, run_sink, run_id=lgbm_run_id, notebook=NOTEBOOK)

# %% [markdown]
# ### Step 6 · All the attempts in one table
# Every approach is now in the experiment: the baseline, the cleaned-data model, the AutoML search and the distributed LightGBM. **How to read the output:**
# AutoML's AUC is the "good enough" bar; LightGBM on the full data should beat the logistic regressions clearly. In the workspace this is the experiment's
# **Compare runs** view, with the AutoML trials nested under their parent run.

# %%
runs = mlflow.search_runs(experiment_names=["exp_ds_credit_risk"], order_by=["attributes.start_time DESC"])
runs = runs[(runs["status"] == "FINISHED") & runs["tags.mlflow.parentRunId"].isna()] if "tags.mlflow.parentRunId" in runs.columns else runs
comparison = runs.reindex(columns=["tags.mlflow.runName", "metrics.test_auc", "metrics.test_pr_auc", "metrics.test_ks", "metrics.test_calibration_gap", "tags.feature_set"])
comparison = comparison.rename(columns=lambda c: c.replace("metrics.", "").replace("tags.", "").replace("mlflow.runName", "run"))
display(comparison.dropna(subset=["test_auc"]).sort_values("test_auc", ascending=False))

# %% [markdown]
# ### Step 7 · Does the challenger earn a review? A written promotion rule
# Beating the candidate is not enough. The rule is printed and applied by code: the challenger needs **(1) at least +0.01 AUC** over the candidate, **(2) a calibration
# gap of at most 0.005**, and **(3) no province materially worse** (more than 0.005 AUC lower). If it passes, the result is **"eligible for independent
# review"**, **not** "promoted": a person who did not build the model must still review it before production. **How to read the output:** `eligible: True` with an empty
# list of reasons, or the exact reasons it fell short.

# %%
v1 = client.get_model_version(MODEL_NAME, "1")
v1_run = client.get_run(v1.run_id)
v1_scores = score_frame(mlflow.spark.load_model(f"runs:/{v1.run_id}/model"), test_df)
candidate = {
    "auc": v1_run.data.metrics["test_auc"], "calibration_gap": v1_run.data.metrics["test_calibration_gap"],
    "auc_by_province": auc_by_group(v1_scores["label"], v1_scores["pd_score"], v1_scores["province"]),
}
challenger = {"auc": lgbm_metrics["auc"], "calibration_gap": lgbm_metrics["calibration_gap"], "auc_by_province": lgbm_by_province}
decision = promotion_decision(candidate, challenger)
print(f"candidate v1: AUC {candidate['auc']:.4f} · challenger LightGBM: AUC {challenger['auc']:.4f} · gain {challenger['auc'] - candidate['auc']:+.4f}")
print(f"eligible for independent review: {decision['eligible']}" + (f" · reasons: {decision['reasons']}" if decision["reasons"] else ""))

# %% [markdown]
# ### Step 8 · Register the challenger as version 2
# Version 2 is registered from the LightGBM run, tagged **`validation_status = challenger`**. Version 1 **stays `candidate`**: nothing is promoted here. `register_once`
# adds version 2 only if the model has exactly one version, so a re-run does not create a version 3. We also save the model card and the **PD reference
# distribution** (the score deciles on the training loans), which Demo 5 uses to watch for drift. **How to read the output:** `created=True` the first time.
# **Why register LightGBM and not the AutoML winner?** It trains on all the data and scores at Spark scale with `PREDICT`; if AutoML scores higher on its sample, that is a finding to discuss,
# not to hide.

# %%
t4 = time.time()
model_uri = f"runs:/{lgbm_run_id}/model"
assert get_model_info(model_uri).signature is not None


def list_versions():
    return [int(v.version) for v in client.search_model_versions(f"name = '{MODEL_NAME}'")]


def register():
    return int(mlflow.register_model(model_uri, MODEL_NAME).version)


version, created = register_once(list_versions, register, expect_versions=1, force=force_register)
version_info = client.get_model_version(MODEL_NAME, str(version))
source_run = client.get_run(version_info.run_id)
tags = {
    "validation_status": "challenger", "owner": OWNER, "intended_use": "training demo, synthetic data",
    "training_table": source_run.data.tags["training_table"],
}
for key, value in tags.items():
    client.set_model_version_tag(MODEL_NAME, str(version), key, value)

existing = {artifact.path for artifact in client.list_artifacts(version_info.run_id)}
if {"pd_reference_edges.json", "model_card.md"} - existing:
    registered_booster = mlflow.lightgbm.load_model(f"runs:/{version_info.run_id}/model")
    pd_train = registered_booster.predict(train_df.select(*MODEL_INPUT_COLS).toPandas())
    edges = psi_edges(pd_train, bins=10)
    card = build_model_card(
        model_name=MODEL_NAME, version=version, intended_use=tags["intended_use"],
        limitations=[
            "Synthetic data: results do not describe any real portfolio.",
            "Gradient-boosted trees are harder to explain than a scorecard; use the feature importance and an independent review.",
            "Validated on one out-of-time window (loans originated from the train cutoff onward).",
            "Challenger only: not independently reviewed, never promoted by this notebook.",
        ],
        training_table=tags["training_table"], data_version=source_run.data.tags["data_version"],
        metrics={name: source_run.data.metrics[f"test_{name}"] for name in ("auc", "pr_auc", "ks", "calibration_gap")}, owner=OWNER,
    )
    client.log_dict(version_info.run_id, {"bins": 10, "edges": edges, "reference": "scores on the training sample"}, "pd_reference_edges.json")
    client.log_text(version_info.run_id, render_model_card_md(card), "model_card.md")
print(f"{MODEL_NAME} v{version} · created={created} · validation_status=challenger (v1 stays candidate)")
log_stage("register_v2", 1, time.time() - t4, run_sink, run_id=version_info.run_id, notebook=NOTEBOOK)

# %% [markdown]
# ### Step 9 · Version 1 against version 2, side by side
# The same comparison you will see in the **ML model item** in the workspace. **How to read the output:** every metric moves the right way for version 2, and
# the calibration gap stays small for both.

# %%
v2_run = client.get_run(client.get_model_version(MODEL_NAME, "2").run_id)
shown = ["test_auc", "test_pr_auc", "test_ks", "test_log_loss", "test_calibration_gap"]
side_by_side = pd.DataFrame({
    f"v1 · {v1_run.data.tags.get('mlflow.runName')}": {m: v1_run.data.metrics.get(m) for m in shown},
    f"v2 · {v2_run.data.tags.get('mlflow.runName')}": {m: v2_run.data.metrics.get(m) for m in shown},
})
display(side_by_side)

# %% [markdown]
# > **Presenter cue** · **Do (in the Fabric UI):** (1) in `exp_ds_credit_risk` expand the AutoML run to show the **nested trials**; (2) open the ML model item
# > `ml_ds_credit_risk_pd` and use **Compare** on version 1 and version 2; (3) point at the tags: v1 `candidate`, v2 `challenger`. **Say:** "A better AUC earns a review. It does not
# > earn production."
#
# ### Checkpoint · is the challenger real, calibrated and registered?
# **If one of these fails, stop and fix it here.** The challenger must genuinely beat the candidate, keep honest probabilities, and carry the right status. We also
# check that no stray experiment was created.

# %% tags=["checkpoint"]
final_v2 = client.get_model_version(MODEL_NAME, "2")
final_run = client.get_run(final_v2.run_id)
assert final_run.data.metrics["test_auc"] > v1_run.data.metrics["test_auc"], "v2 does not beat v1 on out-of-time AUC"
assert final_run.data.metrics["test_calibration_gap"] <= 0.005, final_run.data.metrics["test_calibration_gap"]
assert final_v2.tags.get("validation_status") == "challenger"
assert client.get_model_version(MODEL_NAME, "1").tags.get("validation_status") == "candidate", "v1 must stay a candidate"
assert get_model_info(f"runs:/{final_v2.run_id}/model").signature is not None
assert "lightgbm" in get_model_info(f"runs:/{final_v2.run_id}/model").flavors, "v2 must be a LightGBM-flavour model so PREDICT can score it"
assert final_run.data.metrics["booster_parity_max_abs_diff"] < 1e-6
assert decision["eligible"], decision["reasons"]
experiment_names = {e.name for e in mlflow.search_experiments()} - {"Default"}
assert experiment_names <= {"exp_ds_credit_risk"}, f"stray experiments: {experiment_names}"
print(f"v2 AUC {final_run.data.metrics['test_auc']:.4f} > v1 AUC {v1_run.data.metrics['test_auc']:.4f} · calibrated · challenger · LightGBM flavour · same probabilities as the Spark model · eligible for review · one experiment only")

# %% [markdown]
# ## Going deeper (not run live)
# ### Does the advantage hold in every vintage?
# A model can win overall and still lose on the newest loans. This table compares AUC by **origination year** for both versions. **How to read the output:** version 2 should lead
# in each year; the newest year is the one that matters most for a model about to score future loans.

# %%
vintage_table = pd.DataFrame({
    "v1 (logistic regression)": auc_by_group(v1_scores["label"], v1_scores["pd_score"], v1_scores["vintage"]),
    "v2 (LightGBM)": auc_by_group(lgbm_scores["label"], lgbm_scores["pd_score"], lgbm_scores["vintage"]),
})
display(vintage_table)
fig, ax = plt.subplots(figsize=(6, 4))
ordered = sorted(zip(feature_names, importances), key=lambda pair: pair[1])[-10:]
ax.barh([name for name, _ in ordered], [value for _, value in ordered])
ax.set_title("Top 10 features (LightGBM gain)")
plt.show()
log_stage("vintage_stability", len(vintage_table), 0.0, run_sink, notebook=NOTEBOOK, live=False)

# %% [markdown]
# **Best practice shown:** **AutoML as a baseline with a capped time budget**, reviewed like any model; **every trial logged**; a **fair comparison** on identical features and the same
# out-of-time split; **calibration and per-province checks**, not just AUC; a **written promotion rule** whose result is "eligible for review", never an automatic promotion; and **idempotent
# registration** of the challenger.
#
# **Next:** `nb_ds_05_batch_scoring`, Demo 5, where version 2 scores the whole loan book in batch, with lineage columns, a safe re-run and a drift check.
