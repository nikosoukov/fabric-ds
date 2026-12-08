# %%
import time

import numpy as np
from pyspark.sql import SparkSession, functions as F

from data_gen.loan_book import DEFAULT_ROWS, SEED, generate_loan_book
from ds_helpers.runlog import log_stage, spark_sink

NOTEBOOK = "nb_ds_00_generate_data"
spark = SparkSession.builder.getOrCreate()
spark.conf.set("spark.sql.execution.arrow.pyspark.enabled", "true")
spark.sql("CREATE SCHEMA IF NOT EXISTS ds")
run_sink = spark_sink(spark, "ds.run_log")

# %% [markdown]
# > **SYNTHETIC DATA · for training only · no OSFI or OCA data**
#
# # Prepare the data · `nb_ds_00_generate_data`
#
# ### Where this fits
# This is the **setup notebook** for Part I (Fabric for Data Scientists). It is not shown live. It builds the one table
# every demo uses, `ds.loan_book`, so that Demo 1 can start straight from data. Run it once; running it again rebuilds the
# same table, because every random draw is seeded.
#
# ### What it builds
# `ds.loan_book` in the **`lh_ds`** lakehouse: **500,000 synthetic Canadian retail loans** (mortgages, HELOCs, auto loans,
# credit cards and personal loans) observed on 2025-12-31, with the label `default_12m` (did the loan default in the next
# 12 months?). About 3 % of loans default, which is realistic for a retail book and makes the problem hard in the way real
# credit-risk problems are hard: **rare events**.
#
# ### Why synthetic
# Nothing here comes from a real portfolio. Distributions are invented, the seed is fixed, and the same notebook produces
# the same data on any capacity. That makes every number you see in later demos repeatable.

# %% [markdown]
# ### The data dictionary
# | Column | Meaning | Why a data scientist cares |
# |---|---|---|
# | `loan_id`, `customer_id` | Keys. Customer IDs come from the `silver.customers` **shortcut** | Proves the join to Tuesday's silver layer works without copying data |
# | `province`, `product_type` | Where and what | Segments for monitoring (province) and for different risk behaviour (product) |
# | `origination_date`, `as_of_date`, `months_on_book` | When the loan started, the observation date, and its age | The **out-of-time split** in Demo 1 uses `origination_date` |
# | `balance`, `credit_limit`, `utilization` | Exposure. Limit and utilisation only exist for cards and HELOCs | Utilisation above 90 % is a strong risk signal |
# | `interest_rate`, `rate_type` | Price, and fixed or variable | Variable-rate loans carry extra risk when combined with high LTV |
# | `credit_score`, `annual_income`, `dti`, `ltv` | Borrower strength | The classic scorecard inputs. `ltv` only exists for mortgages and HELOCs |
# | `delinquencies_12m` | Late payments in the last 12 months | Behavioural signal, rises as the credit score falls |
# | `employment_type` | Salaried, self-employed, retired, other | Deliberately **messy** in the raw data, see below |
# | `default_12m` | **The label**: 1 if the loan defaulted within 12 months | What every model in Part I tries to predict |

# %% [markdown]
# ### Seeded problems (so Demo 2 has something real to clean)
# Real data is never clean. This table contains problems on purpose, and **Data Wrangler (Demo 2)** will find them:
# - **0.5 % exact duplicate rows**
# - **2 % missing `annual_income`**
# - **3 % messy `employment_type` labels** such as `"Salaried "` (trailing space), `"SALARIED"` and `"Self-Employed"`
# - **0.1 % negative balances**
#
# ### Two properties that matter later
# 1. **Non-linear risk.** Default depends on interactions (for example high DTI together with a low credit score), not only
#    on straight-line effects. A gradient-boosted model (Demo 4) can learn this; a logistic regression (Demo 1) cannot.
# 2. **Gradual drift.** Credit scores and utilisation drift slowly for loans originated after 2021. Demo 5 detects that
#    shift with the population stability index.

# %% [markdown]
# ### Parameters
# The next cell is tagged **parameters**, so a pipeline or a scheduled run can override these two values. Leave them as they are
# for the demo.

# %% tags=["parameters"]
n_rows = DEFAULT_ROWS
seed = SEED

# %% [markdown]
# ### Step 1 · Read customer IDs through the shortcut
# `silver.customers` is not stored in `lh_ds`. It is a **OneLake shortcut** to the silver lakehouse, a pointer, not a copy.
# We read it like any other table and sample customer IDs from it, so every loan belongs to a real customer record.
# **How to read the output:** the customer count should be 350,000.

# %%
t0 = time.time()
customer_ids = np.array(spark.table("silver.customers").select("customer_id").toPandas()["customer_id"])
print(f"silver.customers (read through the shortcut): {len(customer_ids):,} customers")
log_stage("read_customers_shortcut", len(customer_ids), time.time() - t0, run_sink, notebook=NOTEBOOK, live=False)

# %% [markdown]
# ### Step 2 · Generate the loan book
# The generator is ordinary, tested Python (package `data_gen`, shipped in the Environment `env_ds_osfi`). It runs on the
# driver with NumPy and pandas, which is the right tool at this size: **500,000 rows fit comfortably in memory**, so there is
# no reason to pay for distributed generation.

# %%
t1 = time.time()
pdf = generate_loan_book(n=n_rows, seed=seed, customer_ids=customer_ids)
print(f"generated {len(pdf):,} loans, {pdf.shape[1]} columns")
display(pdf.head(10))
log_stage("generate_loan_book", len(pdf), time.time() - t1, run_sink, notebook=NOTEBOOK, live=False)

# %% [markdown]
# ### Step 3 · Write it to Delta
# We convert to a Spark DataFrame, turn pandas `NaN` into real SQL `NULL` (Spark treats `NaN` as a number, which would hide the
# missing values from `IS NULL` checks), and save the table as **Delta**: open format, versioned, readable by Spark, SQL and
# Power BI. The Delta **version** is printed because later demos log it with every model run, so a model can always be traced
# to the exact data it saw.

# %%
t2 = time.time()
sdf = spark.createDataFrame(pdf)
for column, dtype in sdf.dtypes:
    if dtype == "double":
        sdf = sdf.withColumn(column, F.when(F.isnan(F.col(column)), F.lit(None)).otherwise(F.col(column)))
spark.sql("DROP TABLE IF EXISTS ds.loan_book")
sdf.write.mode("overwrite").format("delta").saveAsTable("ds.loan_book")
data_version = int(spark.sql("DESCRIBE HISTORY ds.loan_book").agg(F.max("version")).first()[0])
spark.table("ds.loan_book").printSchema()
print(f"ds.loan_book written · Delta data_version = {data_version}")
log_stage("write_loan_book", len(pdf), time.time() - t2, run_sink, notebook=NOTEBOOK, live=False)

# %% [markdown]
# ### Checkpoint · does the table look the way the demos expect?
# Every later notebook assumes these facts. The checkpoint reads the table back from Delta (not from memory) and checks them:
# row count, the rare-event base rate, the seeded problems, and that the shortcut join matches every loan.
# **If this cell fails, stop here**: a demo built on a wrong table will give wrong numbers.

# %% tags=["checkpoint"]
book = spark.table("ds.loan_book")
rows = book.count()
base_rate = book.agg(F.avg("default_12m")).first()[0]
duplicates = rows - book.dropDuplicates().count()
missing_income = book.filter(F.col("annual_income").isNull()).count() / rows
messy_employment = book.filter(~F.col("employment_type").isin("salaried", "self_employed", "retired", "other")).count() / rows
joined = book.join(spark.table("silver.customers"), "customer_id").count()

print(f"rows                  {rows:>10,}   (expected {n_rows:,})")
print(f"default rate          {base_rate:>10.2%}   (expected about 3 %)")
print(f"duplicate rows        {duplicates:>10,}   (expected {round(0.005 * n_rows):,})")
print(f"missing income        {missing_income:>10.2%}   (expected about 2 %)")
print(f"messy employment      {messy_employment:>10.2%}   (expected about 3 %)")
print(f"loans joined to silver {joined:>9,}   (expected {rows:,})")

assert rows == n_rows
assert 0.027 <= base_rate <= 0.033, base_rate
assert duplicates == round(0.005 * n_rows), duplicates
assert abs(missing_income - 0.02) <= 0.003, missing_income
assert abs(messy_employment - 0.03) <= 0.004, messy_employment
assert joined == rows, "some loans do not match a silver customer"
log_stage("checkpoint", rows, 0.0, run_sink, notebook=NOTEBOOK, live=False)

# %% [markdown]
# **Best practice shown:** fixed seeds (the same data on every run), the **Delta version logged** so models can be traced to data,
# a **shortcut instead of a copy**, and a **checkpoint that reads the saved table back** rather than trusting memory.
#
# **Next:** `nb_ds_01_spark_ml`, Demo 1, where we frame the credit-risk question and build the first model.
