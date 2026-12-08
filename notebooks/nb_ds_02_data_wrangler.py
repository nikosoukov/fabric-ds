# %%
import inspect
import time

import mlflow
import pandas as pd
from mlflow.models import get_model_info, infer_signature
from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.feature import Imputer, OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import SparkSession, functions as F

from ds_helpers.cleaning import clean_loan_book
from ds_helpers.features import CATEGORIES, MODEL_INPUT_COLS, NUMERIC_FEATURES, case_expression
from ds_helpers.metrics import evaluate_binary
from ds_helpers.runlog import log_stage, spark_sink
from ds_helpers.tracking import log_eval_plots, standard_tags

mlflow.set_experiment("exp_ds_credit_risk")  # every run of every demo lands in this one experiment
mlflow.autolog(disable=True)  # we log explicitly so each run carries what an auditor will ask for
SEED = 20261022
OWNER = "ds-demo"
NOTEBOOK = "nb_ds_02_data_wrangler"
spark = SparkSession.builder.getOrCreate()
run_sink = spark_sink(spark, "ds.run_log")

# %% [markdown]
# > **SYNTHETIC DATA · for training only · no OSFI or OCA data**
#
# # Demo 2 · Data Wrangler
#
# ### Where this fits
# **Part I, Demo 2 of 5 (about 6 minutes).** Demo 1 gave us an honest baseline on the raw data. Real data is never clean, so the next
# step of every data science project is to **profile, clean and engineer features**. Fabric feature on show: **Data Wrangler**, a visual
# tool that profiles a DataFrame, previews each cleaning step, and **writes the code for you**. We then save the result as a
# **Delta table of features** (not a CSV export) and retrain the model. Previous: `nb_ds_01_spark_ml`. Next: `nb_ds_03_mlflow_registry`.
#
# ### The question
# **Does cleaning the data and adding a few well-chosen features make the model better, and can we guarantee the same cleaning
# is applied when we score new loans?** The second half matters as much as the first: a model scored on differently prepared data is
# silently wrong. This is called **training/scoring skew**.

# %% [markdown]
# > **Presenter cue** · **Say:** "Data Wrangler does not hide the work. It writes the code, and you own it."
# > · **Point at:** the Summary panel (missing values, distributions), the preview before you apply a step, and the generated code panel.
#
# ## Live path
# ### Parameters
# Tagged **parameters** so a pipeline can override them. `sample_fraction` controls the size of the pandas sample Data Wrangler works on.

# %% tags=["parameters"]
source_table = "ds.loan_book"
features_table = "ds.loan_features"
sample_fraction = 0.1
train_cutoff = "2024-01-01"
run_name = "lr_wrangled"

# %% [markdown]
# ### Step 1 · Take a sample and profile it
# Data Wrangler works on a **pandas DataFrame in memory**, so we wrangle on a **10 % sample** (about 50,000 loans), not on all
# 500,000. We design the cleaning on the sample, then run the exported function on the full data. The cell below also prints a
# **before** profile of the problems we planted in the data. **How to read the output:** duplicates, messy labels and missing
# incomes are all non-zero, so there is real cleaning to do. The last line of the cell is the DataFrame itself, which is what makes
# the **"Open in Data Wrangler"** prompt appear under the cell.

# %%
t0 = time.time()
source_version = int(spark.sql(f"DESCRIBE HISTORY {source_table}").agg(F.max("version")).first()[0])
df_sample = spark.table(source_table).sample(withReplacement=False, fraction=sample_fraction, seed=SEED).toPandas()
clean_labels = {"salaried", "self_employed", "retired", "other"}
before = {
    "rows": len(df_sample),
    "duplicate rows": int(df_sample.duplicated().sum()),
    "messy employment labels": int((~df_sample["employment_type"].isin(clean_labels)).sum()),
    "missing annual_income": int(df_sample["annual_income"].isna().sum()),
}
print(f"sample of {source_table} (data_version {source_version}): {before}")
log_stage("sample_and_profile", len(df_sample), time.time() - t0, run_sink, notebook=NOTEBOOK)
df_sample.head()

# %% [markdown]
# ### Step 2 · Clean it in Data Wrangler (the live click-through)
# Open Data Wrangler on `df_sample` and apply these operations **in this order**. Each one shows a preview before you commit:
# 1. **Drop duplicate rows**
# 2. **Strip whitespace** on `employment_type`
# 3. **Convert text to lowercase** on `employment_type`
# 4. **Find and replace** `self-employed` with `self_employed` in `employment_type`
# 5. **Fill missing values** in `annual_income` with the **median** (the Summary panel shows the value)
# 6. **One-hot encode** `product_type`
#
# Then choose **Add code to notebook**. Data Wrangler appends a function called `clean_data(df)` in the cell below and leaves your
# original `df_sample` untouched. The cell is empty on purpose: it is where the export lands. If you are not demonstrating the tool,
# skip it; the next step uses the tested library function, which does exactly the same thing.

# %%
# Data Wrangler writes its exported clean_data(df) function in this cell.

# %% [markdown]
# ### Step 3 · One definition of "clean", tested
# `clean_loan_book` (in the `ds_helpers` package inside the Environment) is the same six steps written as an ordinary,
# unit-tested function. **It is the source of truth.** If a Data Wrangler export exists in this session, we compare it with the library
# function and report any difference; the comparison never stops the notebook, because wrangling is exploratory. **How to read the
# output:** the cleaned sample has fewer rows (duplicates gone) and the same function will be applied to the full data next.

# %%
reference = clean_loan_book(df_sample).reset_index(drop=True)
if "clean_data" in globals():
    try:
        pd.testing.assert_frame_equal(clean_data(df_sample.copy()).reset_index(drop=True), reference, check_like=True)
        print("Data Wrangler export is identical to clean_loan_book on the sample")
    except AssertionError as error:
        print(f"Data Wrangler export differs from clean_loan_book (first difference): {str(error)[:300]}")
else:
    print("No Data Wrangler export in this session: using clean_loan_book (the tested fallback)")
print(f"sample after cleaning: {len(reference):,} rows (was {len(df_sample):,})")

# %% [markdown]
# > **Presenter cue** · **Say:** "Wrangle on a sample, export a function, run it on everything. The same function runs again at scoring
# > time, so training and scoring cannot disagree."
#
# ### Step 4 · Apply the same function to all 500,000 loans and save features as Delta
# `pandas_api()` lets the **same pandas function run on the full Spark DataFrame**, distributed. Then we add three engineered features
# a credit analyst would recognise: **`income_to_balance`** (can the borrower carry the debt?), **`high_utilization`** (a revolving line
# more than 90 % used) and **`high_ltv`** (loan above 85 % of the property value). We also give each categorical column a **fixed integer code**
# (`province_code`, `product_type_code`, `employment_type_code`, `rate_type_code`): a **reference mapping**, like a SAS format, defined once in the
# `ds_helpers` package. Tree models such as LightGBM (Demo 4) use these codes directly, which is what lets a registered model score the table later
# **with no extra preparation**. Finally every model input is stored as a **double**, so the table matches the model's signature exactly.
# Features are saved as a **Delta table**, versioned and reusable by every later notebook. **How to read the output:** the row count drops by
# the duplicates, and the new Delta version is the data version later runs will log.

# %%
t1 = time.time()
cleaned = clean_loan_book(spark.table(source_table).pandas_api()).to_spark()
features = (
    cleaned
    .withColumn("income_to_balance", F.col("annual_income") / (F.abs(F.col("balance")) + F.lit(1.0)))
    .withColumn("high_utilization", (F.coalesce(F.col("utilization"), F.lit(0.0)) > 0.9).cast("int"))
    .withColumn("high_ltv", (F.coalesce(F.col("ltv"), F.lit(0.0)) > 0.85).cast("int"))
)
for name, categories in CATEGORIES.items():
    features = features.withColumn(f"{name}_code", F.expr(case_expression(name, categories)))
for column in MODEL_INPUT_COLS:  # CASE literals are DECIMAL in Spark SQL: every model input is stored as a double, as the signature declares
    features = features.withColumn(column, F.col(column).cast("double"))
spark.sql(f"DROP TABLE IF EXISTS {features_table}")
features.write.format("delta").mode("overwrite").saveAsTable(features_table)
features_version = int(spark.sql(f"DESCRIBE HISTORY {features_table}").agg(F.max("version")).first()[0])
features_df = spark.table(features_table)
rows_features = features_df.count()
print(f"{features_table}: {rows_features:,} rows · Delta data_version = {features_version}")
log_stage("clean_and_write_features", rows_features, time.time() - t1, run_sink, notebook=NOTEBOOK)

# %% [markdown]
# ### Step 5 · Prove the cleaning worked (the "after" profile)
# We read the saved table back and repeat the profile. **How to read the output:** every problem from the "before" profile should be
# at zero, and `employment_type` should have exactly four values.

# %%
duplicates_after = rows_features - features_df.dropDuplicates().count()
employment_values = features_df.select("employment_type").distinct().count()
missing_income_after = features_df.filter(F.col("annual_income").isNull()).count()
print(f"after cleaning · duplicate rows: {duplicates_after} · employment_type values: {employment_values} · missing annual_income: {missing_income_after}")

# %% [markdown]
# ### Step 6 · Retrain the same model on the cleaned features
# We keep the model and the split **exactly as in Demo 1** (unweighted logistic regression, train before 2024, test from 2024) and change
# only the data. That makes the comparison fair: any difference comes from the cleaning and the new features, nothing else.

# %%
t2 = time.time()
NUMERIC_COLS = NUMERIC_FEATURES  # the ten original numeric columns plus the three engineered ones
ENGINEERED_COLS = ["income_to_balance", "high_utilization", "high_ltv"]
IMPUTE_COLS = ["annual_income", "ltv", "utilization", "credit_limit"]
CATEGORICAL_COLS = ["province", "product_type", "employment_type", "rate_type"]


def build_pipeline(numeric_cols, classifier):
    imputer = Imputer(inputCols=IMPUTE_COLS, outputCols=[f"{c}_imp" for c in IMPUTE_COLS], strategy="median")
    indexers = [StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep") for c in CATEGORICAL_COLS]
    encoder = OneHotEncoder(
        inputCols=[f"{c}_idx" for c in CATEGORICAL_COLS],
        outputCols=[f"{c}_ohe" for c in CATEGORICAL_COLS],
        handleInvalid="keep",
    )
    numeric_inputs = [f"{c}_imp" if c in IMPUTE_COLS else c for c in numeric_cols]
    assembler = VectorAssembler(inputCols=numeric_inputs + [f"{c}_ohe" for c in CATEGORICAL_COLS], outputCol="features_raw")
    scaler = StandardScaler(inputCol="features_raw", outputCol="features")
    return Pipeline(stages=[imputer, *indexers, encoder, assembler, scaler, classifier])


cutoff = F.lit(train_cutoff).cast("date")
train_df = features_df.filter(F.col("origination_date") < cutoff)
test_df = features_df.filter(F.col("origination_date") >= cutoff)
train_n, test_n = train_df.count(), test_df.count()
train_rate = float(train_df.agg(F.avg("default_12m")).first()[0])
test_rate = float(test_df.agg(F.avg("default_12m")).first()[0])

lr = LogisticRegression(featuresCol="features", labelCol="default_12m", maxIter=50)
model = build_pipeline(NUMERIC_COLS, lr).fit(train_df)
test_pd = (
    model.transform(test_df)
    .select("default_12m", vector_to_array(F.col("probability"))[1].alias("pd_score"))
    .toPandas()
)
metrics = evaluate_binary(test_pd["default_12m"], test_pd["pd_score"])
print({key: round(value, 4) if isinstance(value, float) else value for key, value in metrics.items()})
log_stage("fit_and_score_lr_wrangled", train_n, time.time() - t2, run_sink, notebook=NOTEBOOK)

# %% [markdown]
# ### Step 7 · Log the run and compare with the baseline
# The new run is `lr_wrangled`, tagged `feature_set = wrangled_v1` and pointing at the **new data version** of the features table.
# We then look up the latest `lr_baseline_raw` run from Demo 1 and print the lift. **How to read the output:** a positive lift in AUC means
# the cleaning and features helped; the calibration gap should still be tiny.

# %%
t3 = time.time()
input_cols = NUMERIC_COLS + CATEGORICAL_COLS
input_example = test_df.select(*input_cols).limit(5).toPandas()
signature = infer_signature(input_example, pd.DataFrame({"pd_score": test_pd["pd_score"].head(5).to_numpy()}))

with mlflow.start_run(run_name=run_name) as run:
    run_id = run.info.run_id
    mlflow.set_tags(standard_tags(OWNER, "demo 2: logistic regression on wrangled features", features_version, feature_set="wrangled_v1"))
    mlflow.set_tag("training_table", f"{features_table}@v{features_version}")
    mlflow.log_params({
        "model": "LogisticRegression", "maxIter": 50, "class_weights": "none", "imputer_strategy": "median",
        "engineered_features": ",".join(ENGINEERED_COLS), "train_cutoff": train_cutoff, "seed": SEED,
    })
    mlflow.log_metrics({f"test_{key}": value for key, value in metrics.items()})
    mlflow.log_metrics({"train_rows": train_n, "test_rows": test_n, "train_default_rate": train_rate, "test_default_rate": test_rate})
    log_eval_plots(test_pd["default_12m"], test_pd["pd_score"])
    mlflow.spark.log_model(model, artifact_path="model", signature=signature)
print(f"logged run '{run_name}' · run_id {run_id}")
log_stage("log_run_lr_wrangled", test_n, time.time() - t3, run_sink, run_id=run_id, notebook=NOTEBOOK)

baseline_runs = mlflow.search_runs(
    experiment_names=["exp_ds_credit_risk"],
    filter_string="tags.mlflow.runName = 'lr_baseline_raw'",
    order_by=["attributes.start_time DESC"],
    max_results=1,
)
assert len(baseline_runs) == 1, "run nb_ds_01_spark_ml first: there is no lr_baseline_raw run to compare with"
baseline_auc = float(baseline_runs.iloc[0]["metrics.test_auc"])
lift = pd.DataFrame(
    {"test AUC": [baseline_auc, metrics["auc"]], "calibration gap": [float(baseline_runs.iloc[0]["metrics.test_calibration_gap"]), metrics["calibration_gap"]]},
    index=["lr_baseline_raw (raw data)", "lr_wrangled (cleaned + features)"],
)
display(lift)
print(f"AUC lift from cleaning and features: {metrics['auc'] - baseline_auc:+.4f}")

# %% [markdown]
# > **Presenter cue** · **Say:** "Same model, same split, better data: that is the lift. And the cleaning is now a function with a name,
# > not a series of mouse clicks nobody can repeat."
#
# ### Checkpoint · did cleaning help, and is it repeatable?
# **If one of these fails, stop and fix it here.** A feature table that still contains duplicates, or a model that is not better than
# the baseline, should not feed the next demo.

# %% tags=["checkpoint"]
assert duplicates_after == 0, duplicates_after
assert employment_values == 4, employment_values
assert missing_income_after == 0, missing_income_after
column_types = dict(features_df.dtypes)
assert all(column_types[c] == "double" for c in MODEL_INPUT_COLS), {c: column_types[c] for c in MODEL_INPUT_COLS if column_types[c] != "double"}
assert metrics["auc"] > baseline_auc, f"lr_wrangled AUC {metrics['auc']:.4f} does not beat the baseline {baseline_auc:.4f}"
assert metrics["calibration_gap"] <= 0.005, metrics["calibration_gap"]
assert get_model_info(f"runs:/{run_id}/model").signature is not None
required = ("owner", "purpose", "data_version", "git_commit", "feature_set")
assert all(key in mlflow.get_run(run_id).data.tags for key in required)
print("duplicates 0 · employment_type values 4 · missing income 0 · all 17 model inputs are doubles · lr_wrangled beats lr_baseline_raw · calibrated · signature and tags present")

# %% [markdown]
# ## Going deeper (not run live)
# ### The exact code that scoring will reuse
# This is the source of the function that cleaned the training data. **Batch scoring (Demo 5) calls the same function**, which is how
# we keep training and scoring identical. Because it lives in a package in the Environment, it is reviewed, tested and versioned like
# any other code, and it is committed to Git.

# %%
print(inspect.getsource(clean_loan_book))
log_stage("show_cleaning_source", 0, 0.0, run_sink, notebook=NOTEBOOK, live=False)

# %% [markdown]
# **Best practice shown:** **wrangle on a sample, export a function, apply it to full data**; the **same function at training and scoring**;
# **features stored as Delta**, not CSV exports; a **fair comparison** (same model and split, only the data changes); and a checkpoint
# that proves the cleaning worked by reading the saved table back.
#
# **Next:** `nb_ds_03_mlflow_registry`, Demo 3, where we compare the runs side by side, choose the best one by a written rule, and register
# it as version 1 of the model.
