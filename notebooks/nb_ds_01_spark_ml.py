# %%
import time

import matplotlib.pyplot as plt
import mlflow
import pandas as pd
from mlflow.models import get_model_info, infer_signature
from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.feature import Imputer, OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import SparkSession, functions as F

from ds_helpers.metrics import evaluate_binary
from ds_helpers.runlog import log_stage, spark_sink
from ds_helpers.tracking import log_eval_plots, standard_tags

mlflow.set_experiment("exp_ds_credit_risk")  # every run of every demo lands in this one experiment
mlflow.autolog(disable=True)  # we log explicitly so each run carries what an auditor will ask for
SEED = 20261022
OWNER = "ds-demo"
NOTEBOOK = "nb_ds_01_spark_ml"
spark = SparkSession.builder.getOrCreate()
run_sink = spark_sink(spark, "ds.run_log")

# %% [markdown]
# > **SYNTHETIC DATA · for training only · no OSFI or OCA data**
#
# # Demo 1 · Notebooks and Spark ML
#
# ### Where this fits
# **Part I, Demo 1 of 5 (about 7 minutes).** This is where a data scientist starts: with a notebook attached to a lakehouse
# and an **Environment** that pins the libraries. Fabric features on show: **Spark notebooks**, the **Environment**
# `env_ds_osfi`, the default lakehouse `lh_ds`, a **Spark ML pipeline**, and an **MLflow run** appearing in the experiment
# `exp_ds_credit_risk` without leaving the notebook. Next: `nb_ds_02_data_wrangler`.
#
# ### The question
# **Which loans are likely to default in the next 12 months, and can we defend the model that says so?**
# We predict `default_12m` for a synthetic retail loan book. The goal of this first notebook is not the best model. It is an
# **honest baseline**: a simple, well-understood model, evaluated the way a reviewer would insist on, that every later model
# has to beat.

# %% [markdown]
# > **Presenter cue** · **Say:** "Start small. A baseline you understand is worth more than a clever model you cannot explain."
# > · **Point at:** the Environment `env_ds_osfi` and the default lakehouse `lh_ds` in the notebook explorer, then the Spark
# > session starting. · **Do:** run the next cells top to bottom; each one prints what it found.
#
# ## Live path
# ### Parameters
# The next cell is tagged **parameters**, so a pipeline can override these values. The run name is how you will find this
# run in the experiment later: **name every run**.

# %% tags=["parameters"]
source_table = "ds.loan_book"
train_cutoff = "2024-01-01"
run_name = "lr_baseline_raw"

# %% [markdown]
# ### Step 1 · Look at the data before modelling
# Read the Delta table the setup notebook built, count it, and look at ten rows. Then check the **default rate by product**.
# **How to read the chart:** cards and personal loans default more often than mortgages, which is what we expect, so the
# product type should carry signal.

# %%
t0 = time.time()
raw = spark.table(source_table)
data_version = int(spark.sql(f"DESCRIBE HISTORY {source_table}").agg(F.max("version")).first()[0])
total_rows = raw.count()
display(raw.limit(10))
print(f"{source_table}: {total_rows:,} rows · Delta data_version = {data_version}")

by_product = (
    raw.groupBy("product_type")
    .agg(F.count(F.lit(1)).alias("loans"), F.avg("default_12m").alias("default_rate"))
    .orderBy("product_type")
    .toPandas()
)
fig, ax = plt.subplots(figsize=(6, 3))
ax.bar(by_product["product_type"], by_product["default_rate"])
ax.set_ylabel("default_12m rate")
ax.set_title("Default rate by product (all loans)")
plt.show()
log_stage("read_loan_book", total_rows, time.time() - t0, run_sink, notebook=NOTEBOOK)

# %% [markdown]
# ### Step 2 · Defaults are rare, so accuracy is the wrong metric
# Only about 3 in 100 loans default. A model that predicts **"nobody defaults"** would be about 97 % accurate and completely
# useless. For rare events we judge a model on how well it **ranks** risky loans above safe ones:
# - **AUC** (ROC): the chance that a random defaulter is scored riskier than a random non-defaulter. 0.5 is a coin flip, 1.0 is perfect.
# - **PR-AUC**: precision and recall for the rare class. It is harsher than AUC when positives are rare.
# - **KS**: the largest gap between the score distributions of defaulters and non-defaulters. Credit teams read it like a scorecard.
# - **Calibration gap**: does the average predicted probability match the observed default rate? A **PD** (probability of default)
#   must be a real probability, not just a ranking.

# %%
default_rate = raw.agg(F.avg("default_12m")).first()[0]
print(f"default rate {default_rate:.2%}")
print(f"'nobody defaults' would be {1 - default_rate:.1%} accurate, and would find 0 defaulters")

# %% [markdown]
# ### Step 3 · Check for leakage before choosing features
# **Leakage** means a feature that would not be known when you score a real loan. It makes a model look brilliant in the notebook
# and fail in production. Every feature below is something the lender knows **at the observation date**: borrower attributes,
# loan terms and behaviour up to that date. The label `default_12m` and the date columns are excluded.
# **How to read the output:** the assertion passes silently when no forbidden column is used.

# %%
NUMERIC_COLS = [
    "annual_income", "balance", "credit_limit", "utilization", "interest_rate",
    "credit_score", "dti", "ltv", "delinquencies_12m", "months_on_book",
]
IMPUTE_COLS = ["annual_income", "ltv", "utilization", "credit_limit"]
CATEGORICAL_COLS = ["province", "product_type", "employment_type", "rate_type"]
FEATURE_COLS = NUMERIC_COLS + CATEGORICAL_COLS

date_columns = [name for name, dtype in raw.dtypes if dtype == "date"]
assert "default_12m" not in FEATURE_COLS, "the label must never be a feature"
assert not set(date_columns) & set(FEATURE_COLS), "raw dates are not features"
print(f"{len(FEATURE_COLS)} features, none of them the label or a raw date: {FEATURE_COLS}")

# %% [markdown]
# ### Step 4 · Split by time, not at random
# We **train on loans originated before 2024 and test on loans originated from 2024**. A random split would let the model see
# loans from the same period it is tested on, which flatters it. A bank scores **future** loans, so the honest test is on
# later vintages. This is the **out-of-time** test set, and every number in this workshop is measured on it.
# **How to read the output:** both sets have a similar default rate, and the test set is smaller but still large.

# %%
t1 = time.time()
cutoff = F.lit(train_cutoff).cast("date")
train_df = raw.filter(F.col("origination_date") < cutoff)
test_df = raw.filter(F.col("origination_date") >= cutoff)


def split_stats(df):
    row = df.agg(F.count(F.lit(1)).alias("n"), F.avg("default_12m").alias("rate")).first()
    return {"n": int(row["n"]), "rate": float(row["rate"])}


train_stats, test_stats = split_stats(train_df), split_stats(test_df)
print(f"train (before {train_cutoff}): {train_stats['n']:,} rows, default rate {train_stats['rate']:.4f}")
print(f"test  (from   {train_cutoff}): {test_stats['n']:,} rows, default rate {test_stats['rate']:.4f}")
log_stage("out_of_time_split", train_stats["n"] + test_stats["n"], time.time() - t1, run_sink, notebook=NOTEBOOK)

# %% [markdown]
# ### Step 5 · One Spark ML pipeline for all the preparation
# A **pipeline** chains the preparation and the model into a single object: fill missing numbers (**Imputer**), turn categories into
# numbers (**StringIndexer**, **OneHotEncoder**), assemble a feature vector (**VectorAssembler**), put features on one scale
# (**StandardScaler**), then fit a **LogisticRegression**. Because the fitted pipeline contains every step, **scoring applies exactly
# the same transformations as training**, so the two cannot drift apart.
#
# We use **plain logistic regression with no class weights**. Re-weighting the rare class improves some ranking metrics but pushes
# the predicted probabilities away from reality. This model's output is a PD, so we keep it honest.

# %%
def build_pipeline(classifier):
    imputer = Imputer(inputCols=IMPUTE_COLS, outputCols=[f"{c}_imp" for c in IMPUTE_COLS], strategy="median")
    indexers = [StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep") for c in CATEGORICAL_COLS]
    encoder = OneHotEncoder(
        inputCols=[f"{c}_idx" for c in CATEGORICAL_COLS],
        outputCols=[f"{c}_ohe" for c in CATEGORICAL_COLS],
        handleInvalid="keep",
    )
    numeric_inputs = [f"{c}_imp" if c in IMPUTE_COLS else c for c in NUMERIC_COLS]
    assembler = VectorAssembler(inputCols=numeric_inputs + [f"{c}_ohe" for c in CATEGORICAL_COLS], outputCol="features_raw")
    scaler = StandardScaler(inputCol="features_raw", outputCol="features")
    return Pipeline(stages=[imputer, *indexers, encoder, assembler, scaler, classifier])


lr = LogisticRegression(featuresCol="features", labelCol="default_12m", maxIter=50)
pipeline = build_pipeline(lr)
print("pipeline stages:", [type(stage).__name__ for stage in pipeline.getStages()])

# %% [markdown]
# ### Step 6 · Fit, score the out-of-time test set, evaluate
# Fit on the training loans only, then score the **test** loans. **How to read the output:** an AUC between 0.70 and 0.85 is a
# realistic, imperfect model (synthetic data, simple model). The **calibration gap** should be tiny, because unweighted logistic
# regression is calibrated by construction.

# %%
t2 = time.time()
model = pipeline.fit(train_df)
test_pd = (
    model.transform(test_df)
    .select("default_12m", vector_to_array(F.col("probability"))[1].alias("pd_score"))
    .toPandas()
)
metrics = evaluate_binary(test_pd["default_12m"], test_pd["pd_score"])
print({key: round(value, 4) if isinstance(value, float) else value for key, value in metrics.items()})
log_stage("fit_and_score_lr_baseline", train_stats["n"], time.time() - t2, run_sink, notebook=NOTEBOOK)

# %% [markdown]
# > **Presenter cue** · **Say:** "AUC tells us the model ranks well. The calibration gap tells us the probabilities are honest.
# > We need both before we call anything a PD." · **Point at:** `auc`, `ks` and `calibration_gap` in the printed dictionary.
#
# ### Step 7 · Log the run to `exp_ds_credit_risk`
# An **MLflow run** records everything needed to reproduce and defend the model: **parameters**, **metrics**, **tags**,
# **artifacts** (ROC and calibration plots) and the **model itself with its signature** (the input and output schema, which
# batch scoring later requires). The five standard tags answer an auditor's first questions: who owns it, what it is for,
# **which data version** trained it, which code version, and which feature set.

# %%
input_example = test_df.select(*FEATURE_COLS).limit(5).toPandas()
signature = infer_signature(input_example, pd.DataFrame({"pd_score": test_pd["pd_score"].head(5).to_numpy()}))

t3 = time.time()
with mlflow.start_run(run_name=run_name) as run:
    run_id = run.info.run_id
    mlflow.set_tags(standard_tags(OWNER, "demo 1: spark ml baseline", data_version, feature_set="raw"))
    mlflow.set_tag("training_table", f"{source_table}@v{data_version}")
    mlflow.log_params({
        "model": "LogisticRegression", "maxIter": 50, "class_weights": "none", "imputer_strategy": "median",
        "train_cutoff": train_cutoff, "seed": SEED,
    })
    mlflow.log_metrics({f"test_{key}": value for key, value in metrics.items()})
    mlflow.log_metrics({
        "train_rows": train_stats["n"], "test_rows": test_stats["n"],
        "train_default_rate": train_stats["rate"], "test_default_rate": test_stats["rate"],
    })
    log_eval_plots(test_pd["default_12m"], test_pd["pd_score"])
    mlflow.spark.log_model(model, artifact_path="model", signature=signature)
print(f"logged run '{run_name}' · run_id {run_id}")
log_stage("log_run_lr_baseline_raw", test_stats["n"], time.time() - t3, run_sink, run_id=run_id, notebook=NOTEBOOK)

# %% [markdown]
# > **Presenter cue** · **Do:** open the experiment `exp_ds_credit_risk` in the workspace and show the new run `lr_baseline_raw`
# > (parameters, metrics, tags, the ROC and calibration plots). **Say:** "No export, no copy: the run is in the workspace the
# > moment the cell finishes."
#
# ### Checkpoint · is this baseline ready to be beaten?
# These checks must hold for the demos that follow. **If one fails, fix it here**: do not carry a weak baseline forward.

# %% tags=["checkpoint"]
run_tags = mlflow.get_run(run_id).data.tags
required = ("owner", "purpose", "data_version", "git_commit", "feature_set")
assert all(key in run_tags for key in required), {k: run_tags.get(k) for k in required}
assert 0.70 <= metrics["auc"] <= 0.85, f"test AUC {metrics['auc']:.3f} is outside the 0.70 to 0.85 band"
assert metrics["calibration_gap"] <= 0.005, f"calibration gap {metrics['calibration_gap']:.4f} is above 0.005"
assert get_model_info(f"runs:/{run_id}/model").signature is not None, "the model was logged without a signature"
print(f"run {run_name}: AUC {metrics['auc']:.4f} · PR-AUC {metrics['pr_auc']:.4f} · KS {metrics['ks']:.4f} · calibration gap {metrics['calibration_gap']:.4f}")
print("tags:", {key: run_tags[key] for key in required})

# %% [markdown]
# ## Going deeper (not run live)
# These cells are for the data scientist reading the notebook later. They are not part of the 7-minute demo.
#
# ### Python or Spark? Start with the smallest engine that does the job
# Fabric offers a single-node **Python notebook** and a **Spark notebook**. The same baseline fits comfortably on a 10 % sample in
# plain scikit-learn. Use Spark when the data stops fitting in memory or when training time matters; until then, a Python notebook
# is cheaper and just as good. **How to read the output:** the two AUCs should be close, and the sample model trains in a fraction of the time.

# %%
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression as SklearnLogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder as SklearnOneHotEncoder, StandardScaler as SklearnScaler

t_sk = time.time()
sample = raw.sample(withReplacement=False, fraction=0.1, seed=SEED).toPandas()
is_train = (pd.to_datetime(sample["origination_date"]) < pd.Timestamp(train_cutoff)).to_numpy()
features = sample[FEATURE_COLS].copy()
features[CATEGORICAL_COLS] = features[CATEGORICAL_COLS].fillna("none")
sk_model = make_pipeline(
    ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), SklearnScaler()), NUMERIC_COLS),
        ("cat", SklearnOneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
    ]),
    SklearnLogisticRegression(max_iter=300),
)
sk_model.fit(features[is_train], sample["default_12m"][is_train])
sk_auc = roc_auc_score(sample["default_12m"][~is_train], sk_model.predict_proba(features[~is_train])[:, 1])
print(f"scikit-learn on a {len(sample):,}-row sample: AUC {sk_auc:.4f} in {time.time() - t_sk:.0f} s")
print(f"Spark ML on all {total_rows:,} rows:           AUC {metrics['auc']:.4f}")
log_stage("sklearn_sample_comparison", len(sample), time.time() - t_sk, run_sink, notebook=NOTEBOOK, live=False)

# %% [markdown]
# ### Are the probabilities honest? A calibration table
# The calibration **plot** is saved with the run. Here is the same idea as a table: group the test loans into ten equal-sized
# buckets by predicted PD and compare the average prediction with what really happened. **How to read the output:** in a
# calibrated model `mean_pd` and `observed_rate` sit side by side in every bucket.

# %%
calibration = (
    test_pd.assign(bucket=pd.qcut(test_pd["pd_score"], 10, labels=False, duplicates="drop"))
    .groupby("bucket")
    .agg(loans=("default_12m", "size"), mean_pd=("pd_score", "mean"), observed_rate=("default_12m", "mean"))
)
display(calibration)

# %% [markdown]
# **Best practice shown:** a **pinned Environment** (the same libraries on every run), **fixed seeds**, an **out-of-time test set**,
# the **data version logged with the run**, a **leakage check**, an **unweighted baseline** so the PD stays honest, and **logging
# every stage**.
#
# **Next:** `nb_ds_02_data_wrangler`, Demo 2, where we clean the data visually with Data Wrangler and see whether the cleaned
# features beat this baseline.
