# %%
import time

import matplotlib.pyplot as plt
import mlflow
from mlflow import MlflowClient
from mlflow.models import get_model_info
from pyspark.ml.functions import vector_to_array
from pyspark.sql import SparkSession, functions as F

from ds_helpers.drift import psi_edges
from ds_helpers.model_card import build_model_card, render_model_card_md
from ds_helpers.registry import register_once
from ds_helpers.runlog import log_stage, spark_sink

mlflow.set_experiment("exp_ds_credit_risk")  # every run of every demo lands in this one experiment
mlflow.autolog(disable=True)
OWNER = "ds-demo"
NOTEBOOK = "nb_ds_03_mlflow_registry"
MODEL_NAME = "ml_ds_credit_risk_pd"
client = MlflowClient()
spark = SparkSession.builder.getOrCreate()
run_sink = spark_sink(spark, "ds.run_log")

# %% [markdown]
# > **SYNTHETIC DATA · for training only · no OSFI or OCA data**
#
# # Demo 3 · MLflow experiments and the model registry
#
# ### Where this fits
# **Part I, Demo 3 of 5 (about 8 minutes).** Two models are now logged: the baseline (Demo 1) and the cleaned-data model (Demo 2). This is the
# moment a team has to **choose one and be able to defend the choice**. Fabric features on show: the **ML experiment** item
# (`exp_ds_credit_risk`) with **Compare runs**, and the **ML model** item (`ml_ds_credit_risk_pd`) with **versions, signatures and tags**.
# Previous: `nb_ds_02_data_wrangler`. Next: `nb_ds_04_automl_synapseml`.
#
# ### The question
# **If someone asks in a year "which data and which code produced this model?", can we answer in one click?** An experiment keeps every
# run's parameters, metrics and artifacts. The registry turns the chosen run into a **versioned, traceable asset** with an owner and a
# validation status, instead of "the model on someone's laptop".

# %% [markdown]
# > **Presenter cue** · **Say:** "If you can't say which data and which code produced a model, you can't defend it. MLflow records both."
#
# ## Live path
# ### Parameters
# `force_register` exists for the rare case where you really want an extra version. Leave it `False`: re-running this notebook must
# **not** create a second version by accident.

# %% tags=["parameters"]
force_register = False

# %% [markdown]
# ### Step 1 · Every run, side by side
# `mlflow.search_runs` returns the experiment as a table. **How to read the output:** one row per finished run, best AUC first, with the
# columns an auditor asks for: the **feature set**, the **data version** that trained it, and the out-of-time metrics. In the workspace
# the same table is the **Compare runs** view of the experiment item.

# %%
t0 = time.time()
runs = mlflow.search_runs(experiment_names=["exp_ds_credit_risk"], order_by=["attributes.start_time DESC"])
runs = runs[runs["status"] == "FINISHED"]
columns = {
    "run_id": "run_id", "tags.mlflow.runName": "run", "metrics.test_auc": "test_auc", "metrics.test_pr_auc": "test_pr_auc",
    "metrics.test_ks": "test_ks", "metrics.test_calibration_gap": "calibration_gap", "tags.feature_set": "feature_set",
    "tags.data_version": "data_version", "start_time": "start_time",
}
table = runs.reindex(columns=list(columns)).rename(columns=columns).dropna(subset=["test_auc"])
display(table.sort_values("test_auc", ascending=False).drop(columns=["run_id"]))
log_stage("list_runs", len(table), time.time() - t0, run_sink, notebook=NOTEBOOK)

# %% [markdown]
# ### Step 2 · Choose by a written rule, not by feel
# The rule is deterministic and printed, so anyone can re-run it and get the same answer: **among the Spark ML logistic-regression runs
# (`lr_baseline_raw`, `lr_wrangled`), take the highest out-of-time AUC; if tied, the latest run.** We restrict the rule to those two names
# on purpose: Demo 4 will add challengers, and challengers are registered as a *separate* version with a different status. **How to read
# the output:** the chosen run should be `lr_wrangled`, because Demo 2 showed the cleaned features help.

# %%
RULE_RUNS = ["lr_baseline_raw", "lr_wrangled"]
eligible = table[table["run"].isin(RULE_RUNS)].sort_values(["test_auc", "start_time"], ascending=[False, False])
assert len(eligible) > 0, "run nb_ds_01_spark_ml and nb_ds_02_data_wrangler first"
best = eligible.iloc[0]
print(f"rule: highest test AUC among {RULE_RUNS}, latest wins ties")
print(f"chosen: {best['run']} (run_id {best['run_id']}) with test AUC {best['test_auc']:.4f}")

# %% [markdown]
# ### Step 3 · Register it as version 1, with a signature
# `mlflow.register_model` creates the **ML model item** `ml_ds_credit_risk_pd` if it does not exist, and adds a **version** that points back to the
# run that produced it. We first **assert the model has a signature** (the schema of its inputs and outputs): batch scoring in Demo 5 (the
# `PREDICT` function) refuses a model without one. `register_once` registers **only if the model has no version yet**, so a second run of this
# notebook finds version 1 and moves on. **How to read the output:** `created=True` the first time, `False` on a re-run.

# %%
t1 = time.time()
model_uri = f"runs:/{best['run_id']}/model"
assert get_model_info(model_uri).signature is not None, "log the model with a signature first"


def list_versions():
    return [int(v.version) for v in client.search_model_versions(f"name = '{MODEL_NAME}'")]


def register():
    return int(mlflow.register_model(model_uri, MODEL_NAME).version)


version, created = register_once(list_versions, register, expect_versions=0, force=force_register)
print(f"{MODEL_NAME} v{version} · created={created}")
version_info = client.get_model_version(MODEL_NAME, str(version))
source_run = client.get_run(version_info.run_id)
print(f"v{version} points back to run {version_info.run_id} ({source_run.data.tags.get('mlflow.runName')})")
log_stage("register_v1", 1, time.time() - t1, run_sink, run_id=version_info.run_id, notebook=NOTEBOOK)

# %% [markdown]
# ### Step 4 · Tag the version: who owns it, what it is for, how it is validated
# Tags are how a model carries its **governance status**. This version is a **candidate**: chosen, but not independently reviewed. The
# `training_table` tag names the exact feature table and Delta version that trained it. We also save a small **model card** (intended use,
# limitations, metrics) and the **PD reference distribution** (the decile edges of the scores on the training sample) next to the run. Demo 5
# uses that reference to detect drift. **How to read the output:** the tags printed should be exactly the four below.

# %%
t2 = time.time()
tags = {
    "validation_status": "candidate",
    "owner": OWNER,
    "intended_use": "training demo, synthetic data",
    "training_table": source_run.data.tags["training_table"],
}
for key, value in tags.items():
    client.set_model_version_tag(MODEL_NAME, str(version), key, value)

metrics = {name: source_run.data.metrics[f"test_{name}"] for name in ("auc", "pr_auc", "ks", "calibration_gap")}
card = build_model_card(
    model_name=MODEL_NAME, version=version, intended_use=tags["intended_use"],
    limitations=[
        "Synthetic data: results do not describe any real portfolio.",
        "Logistic regression: linear effects only, so it cannot capture interactions.",
        "Validated on one out-of-time window (loans originated from the train cutoff onward).",
        "Not independently reviewed: validation_status is 'candidate'.",
    ],
    training_table=tags["training_table"], data_version=source_run.data.tags["data_version"], metrics=metrics, owner=OWNER,
)
existing = {artifact.path for artifact in client.list_artifacts(version_info.run_id)}
if {"pd_reference_edges.json", "model_card.md"} - existing:
    table_name = tags["training_table"].split("@")[0]
    cutoff = F.lit(source_run.data.params["train_cutoff"]).cast("date")
    train_df = spark.table(table_name).filter(F.col("origination_date") < cutoff)
    scored = mlflow.spark.load_model(f"runs:/{version_info.run_id}/model").transform(train_df)
    pd_train = scored.select(vector_to_array(F.col("probability"))[1].alias("pd_score")).toPandas()["pd_score"]
    edges = psi_edges(pd_train, bins=10)
    client.log_dict(version_info.run_id, {"bins": 10, "edges": edges, "reference": "scores on the training sample"}, "pd_reference_edges.json")
    client.log_text(version_info.run_id, render_model_card_md(card), "model_card.md")
    print(f"saved pd_reference_edges.json ({len(edges)} edges) and model_card.md on run {version_info.run_id}")
print({key: client.get_model_version(MODEL_NAME, str(version)).tags[key] for key in tags})
log_stage("tag_and_document_v1", 1, time.time() - t2, run_sink, run_id=version_info.run_id, notebook=NOTEBOOK)

# %% [markdown]
# ### Step 5 · The evidence trail
# One line that answers the audit question: **notebook → run → model version → (later) scores table**. Demo 5 writes the last link, the scores, with the model
# name and version on every row.

# %%
print(f"{NOTEBOOK}  →  run {version_info.run_id} ({source_run.data.tags['mlflow.runName']}, data {tags['training_table']})  →  {MODEL_NAME} v{version}  →  ds.loan_scores (Demo 5)")

# %% [markdown]
# > **Presenter cue** · **Do (in the Fabric UI):** (1) open `exp_ds_credit_risk` and use **Compare runs** to chart the metrics; (2) open the run
# > `lr_wrangled` and show parameters, metrics, tags and the ROC and calibration plots; (3) open the ML model item `ml_ds_credit_risk_pd`, version 1:
# > its **signature**, its **tags** and the link back to the run. **Say:** "The registry turns 'the model on someone's laptop' into a versioned,
# > traceable asset."
#
# ### Checkpoint · is version 1 defensible?
# **If one of these fails, stop and fix it here:** an unsigned, untagged or untraceable version should never reach Demo 5.

# %% tags=["checkpoint"]
final = client.get_model_version(MODEL_NAME, "1")
final_run = client.get_run(final.run_id)
assert get_model_info(f"runs:/{final.run_id}/model").signature is not None, "v1 has no signature"
assert final.tags.get("validation_status") == "candidate"
assert all(key in final.tags for key in ("owner", "intended_use", "training_table"))
assert "data_version" in final_run.data.tags and "git_commit" in final_run.data.tags
assert {"pd_reference_edges.json", "model_card.md"} <= {artifact.path for artifact in client.list_artifacts(final.run_id)}
assert len(list_versions()) >= 1
print(f"v1: signature present · 4 tags · source run has data_version and git_commit · model card and PD reference saved · versions now: {sorted(list_versions())}")

# %% [markdown]
# ## Going deeper (not run live)
# ### The model card, and a picture of the runs
# A **model card** is the one-page summary an independent reviewer reads first: intended use, limitations, training data, performance. It is saved
# with the run, so it travels with the model. Below, the card for version 1 and a chart of the AUC of every run in the experiment.

# %%
print(render_model_card_md(card))
chart = table.sort_values("start_time")
fig, ax = plt.subplots(figsize=(7, 3))
ax.barh([f"{name} ({str(rid)[:6]})" for name, rid in zip(chart["run"], chart["run_id"])], chart["test_auc"])
ax.set_xlim(0.7, 0.9)
ax.set_xlabel("out-of-time test AUC")
ax.set_title("Runs in exp_ds_credit_risk")
plt.show()
log_stage("show_model_card_and_chart", len(chart), 0.0, run_sink, notebook=NOTEBOOK, live=False)

# %% [markdown]
# **Best practice shown:** **one experiment per business question**; **named runs**; **data version and code version logged** with every run; a
# **signature** on every model; **tags for owner, intended use and validation status**; a **written selection rule**; and **idempotent
# registration** so a re-run cannot silently create extra versions.
#
# **Next:** `nb_ds_04_automl_synapseml`, Demo 4, where AutoML and distributed LightGBM try to beat this candidate, and the best challenger becomes version 2.
