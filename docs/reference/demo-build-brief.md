# OSFI Session 3 · Demo build brief for GitHub Copilot

**Session:** Microsoft Fabric for Data Scientists & SAS to Python · Thursday, October 22, 2026 · 9:30–11:30 a.m. ET (Teams, recorded)
**Presenter:** Nicolas Soukoff · **Deck:** "Fabric Data Science and SAS to Python for OSFI.pptx" (38 slides, dark L100 style; slide numbers below refer to this deck)
**Purpose of this file:** give GitHub Copilot (agent mode, Visual Studio / VS Code) everything it needs to build the nine live demos so they match the deck item for item. Section 9 has the prompts to paste, in order.

---

## 0. Non-negotiables

1. **Synthetic data only.** Every notebook starts with a markdown banner: `SYNTHETIC DATA · for training only · no OSFI or OCA data`. No real names, SINs, or official program parameters.
2. **Names must match the deck exactly** (section 3). The deck's demo transitions call items by these names.
3. **Same platform as Oct 20:** Fabric F4 capacity in Canada Central, Dev workspace Git-connected to GitHub (personal repo, as for the Oct 20 kit).
4. **Every notebook runs top to bottom in under 3 minutes on F4**, is pre-run before the session, and keeps its outputs saved (that's the fallback if a live run stalls).
5. **Best practices are part of the demo, not an afterthought.** Section 7 lists the build rules; sections 4 and 5 list, for each demo, the practices it must visibly show. The deck's two Best Practices slides (17 and 31) mark those items "◆ In demo"; after rehearsal, switch the ones you validated to "✓ Tested".
6. **Illustrative actuarial parameters are clearly labelled** `is_illustrative = true` and never presented as official CPP, EI or OAS values. The audience is the Office of the Chief Actuary.

### Workspace choice (decide before prompting)
- **Option A (recommended):** a new workspace `OSFI-DS-SAS-Dev` on the same F4 capacity, Git-connected to the same repo under folder `/fabric-ds-sas-workspace`. `lh_ds` reaches Tuesday's `lh_silver` through a **cross-workspace OneLake shortcut** (it shows the "shortcut, don't copy" practice).
- **Option B:** reuse Tuesday's Dev workspace. Faster to set up; the shortcut becomes same-workspace.

---

## 1. Repository layout

```
ds-sas/                                  # new top-level folder in the existing workshop repo (or a sibling repo)
  README.md                              # how to generate data, import notebooks, run, reset
  docs/
    demo-build-brief.md                  # this file
    runbook.md                           # generated in Prompt 5: click-by-click demo script with timings
    rehearsal-checklist.md               # generated in Prompt 5
    screenshots/                         # fallback captures of each key moment
  src/
    ds_helpers/
      __init__.py
      cleaning.py                        # clean_loan_book(): mirror of the Data Wrangler export
      metrics.py                         # ks_statistic(), evaluate_binary() (AUC, PR-AUC, log loss, KS)
      tracking.py                        # standard_tags(), log_eval_plots() (ROC, calibration, importance)
      runlog.py                          # log_stage(stage, rows, seconds) -> Delta run_log table
    oca_helpers/
      __init__.py
      layout.py                          # layout spec loader; 1-based SAS positions -> 0-based colspecs
      fixed_width.py                     # parse (pandas + Spark) and write fixed-width files
      rules.py                           # validation rules as data; apply_rules() -> clean, rejects
      sas_compat.py                      # round_half_up, sas_sum, sas_lt, sort_like_sas, sas_date_to_ts
      recon.py                           # control_totals(), compare_frames(), compare_files()
      runlog.py
  config/
    earnings_layout.json                 # fixed-width layout of earnings_2025.txt (section 2.2)
    interface_layout.json                # fixed-width layout of the projection interface file
    validation_rules.json                # rule_name, description, pandas_expr, spark_sql_expr
  data_gen/
    gen_loan_book.py                     # section 2.1
    gen_oca_files.py                     # section 2.2
  sas/                                   # SAS 9.4 reference programs: SHOWN on screen, never executed
    01_import.sas
    02_validate.sas
    03_stats_macro.sas
    04_projection.sas
  notebooks/                             # .ipynb authored here, imported into Fabric, then committed from Fabric
    nb_ds_00_generate_data.ipynb
    nb_ds_01_spark_ml.ipynb
    nb_ds_02_data_wrangler.ipynb
    nb_ds_03_mlflow_registry.ipynb
    nb_ds_04_automl_synapseml.ipynb
    nb_ds_05_batch_scoring.ipynb
    nb_sas_00_generate_data.ipynb
    nb_sas_01_import.ipynb
    nb_sas_02_validate.ipynb
    nb_sas_03_statistics.ipynb
    nb_sas_04_projection.ipynb
    nb_sas_05_reconcile.ipynb
  pipelines/
    pl_ds_monthly_scoring.md             # activity-by-activity definition to build in the Fabric UI
    pl_oca_annual.md
  tests/
    test_sas_compat.py
    test_fixed_width.py
    test_rules.py
    test_recon.py
    test_cleaning.py
    test_metrics.py
```

**Notebook format:** author `.ipynb`, import into Fabric (Import notebook), attach the lakehouse and Environment, run, then commit from the Fabric Source control pane so the Git copy is Fabric's own format. Helpers ship to Fabric as a wheel or plain `.py` files in the Environment (Spark notebooks) and in the notebook **resources** folder (Python notebooks).

---

## 2. Synthetic data, exact specifications

### 2.1 Part I · synthetic Canadian retail loan book → `lh_ds` table `ds.loan_book`

- **Rows:** 500,000 · **seed:** `20261022` · generated in `nb_ds_00_generate_data` (Spark notebook, NumPy + pandas then `spark.createDataFrame`, or pure PySpark).
- **Columns and distributions**

| Column | Type | Rule |
|---|---|---|
| loan_id | string | `L` + 9-digit zero-padded sequence |
| customer_id | string | `C` + 8 digits, ~350,000 distinct (some customers hold 2–3 loans). If `lh_silver.silver.customers` is reachable, sample its customer IDs instead so the join works |
| province | string | ON .385, QC .222, BC .137, AB .118, MB .036, SK .030, NS .027, NB .021, NL .014, PE .004, YT .002, NT .002, NU .002 |
| product_type | string | mortgage .30, heloc .12, auto .18, card .28, personal .12 |
| origination_date | date | uniform 2018-01-01 → 2025-06-30 |
| as_of_date | date | 2025-12-31 (constant) |
| months_on_book | int | derived |
| balance | decimal(14,2) | lognormal by product; medians ≈ mortgage 320k, heloc 60k, auto 28k, card 4k, personal 15k |
| credit_limit | decimal(14,2) | card and heloc only, else null |
| utilization | double | balance / credit_limit, clipped 0–1.2; null when no limit |
| interest_rate | double | product ranges (mortgage 3–7 %, heloc 5–9 %, auto 5–11 %, card 19.99–22.99 %, personal 7–14 %) |
| rate_type | string | fixed / variable for mortgage, heloc, personal; null otherwise |
| credit_score | int | normal(720, 70), clipped 300–900 |
| annual_income | double | lognormal, median ≈ 78k; **2 % missing** |
| dti | double | 0.05–0.65 |
| ltv | double | mortgage / heloc only, 0.20–0.95; null otherwise |
| delinquencies_12m | int | Poisson, λ rising as credit_score falls |
| employment_type | string | salaried .62, self_employed .14, retired .14, other .10; **3 % dirty variants** (`"Salaried "`, `"SALARIED"`, `"Self-Employed"`) |
| default_12m | int | label from a logistic score: `-3.6 + 0.9·z(dti) − 1.4·z(credit_score) + 0.6·delinquencies_12m + 0.5·[utilization>0.9] + 0.4·[ltv>0.85] + 0.3·[self_employed] + product effect + noise`; calibrate the intercept so the base rate is **≈ 3 %** |

- **Seeded data-quality issues** (for Data Wrangler): 0.5 % exact duplicate rows, 0.1 % negative balances, the employment_type variants, 2 % missing income.
- **Out-of-time split** used everywhere: train = `origination_date < 2024-01-01`, test = `origination_date >= 2024-01-01`.
- Write as Delta to schema `ds` (schema-enabled lakehouse). Log the Delta version after writing; notebooks log it as `data_version`.

### 2.2 Part II · synthetic actuarial-style files → `lh_oca`

**Reference tables (Delta, schema `ref`)**
- `ref.provinces`: code, name_en, name_fr (13 rows).
- `ref.plan_parameters` **(illustrative, not official)**: year 2016–2035; `max_pensionable_earnings` starts at 55,000 in 2016 and grows 3 % a year, rounded to the nearest 100; `basic_exemption` = 3,500; `contribution_rate_ee` = 0.0495; scenario column `A` (base) and `B` (+0.005 from 2026 on); `is_illustrative` = true on every row.

**File 1 · `Files/raw/esdc/earnings_2025.txt`** (stand-in for ESDC/Sercan flat ASCII)
- 1,000,000 records · seed `20261022` · ASCII · `\n` line ends · record length 53 · numeric fields right-aligned and space-padded with two decimals; character fields left-aligned.
- Layout (`config/earnings_layout.json`), SAS 1-based positions:

| Field | SAS INPUT | Start | Length | Python colspec | Type |
|---|---|---|---|---|---|
| person_id | `@1 person_id $10.` | 1 | 10 | (0, 10) | char |
| birth_year | `@11 birth_year 4.` | 11 | 4 | (10, 14) | int |
| sex | `@15 sex $1.` | 15 | 1 | (14, 15) | char M/F |
| province | `@16 province $2.` | 16 | 2 | (15, 17) | char |
| record_year | `@18 record_year 4.` | 18 | 4 | (17, 21) | int |
| empl_earn | `@22 empl_earn 11.` | 22 | 11 | (21, 32) | decimal |
| self_earn | `@33 self_earn 11.` | 33 | 11 | (32, 43) | decimal |
| contrib_ee | `@44 contrib_ee 9.` | 44 | 9 | (43, 52) | decimal |
| status | `@53 status $1.` | 53 | 1 | (52, 53) | char A/R/D/blank |

- Values: empl_earn lognormal median ≈ 52k with 10 % zeros; self_earn zero for 85 %, else lognormal median ≈ 30k; status A .85, R .10, D .01, blank .04; birth_year 1940–2007.
- `contrib_ee = round_half_up(rate × max(0, min(empl_earn + self_earn, MPE) − BE), 2)` using the illustrative 2025 parameters. **Rounding is SAS-style (half away from zero) on purpose:** it powers the rounding moment in Demo 9.
- **Seeded anomalies (~1.5 % total):** negative empl_earn 0.3 %; blank empl_earn (spaces) 0.4 %; birth_year outside 1925–2009 0.2 %; province `XX` 0.2 %; duplicate (person_id, record_year) 0.2 %; contrib_ee above the illustrative maximum 0.2 %.

**File 2 · `Files/raw/cra/cra_2025.xpt`** (stand-in for CRA SAS files)
- SAS transport **version 5** written with `pyreadstat.write_xport(df, path, file_format_version=5)`; 200,000 rows; uppercase names of 8 characters or fewer: `PERSONID` (char 10), `RECYEAR` (num), `TOTINC` (num), `NETINC` (num), `PROV` (char 2); ~70 % of PERSONIDs also in earnings_2025.txt.
- Read back with `pandas.read_sas(path, format="xport", encoding="latin-1")` (without `encoding`, character columns come back as bytes; show that once as a gotcha).

**Reference outputs (stand-ins for SAS outputs)**, built by an *independent* implementation in `nb_sas_00_generate_data`:
- `Files/reference/stats_2025_reference.csv`: statistics by province × sex computed with **DuckDB SQL** (not pandas), SAS-style rounding to 2 decimals.
- `Files/reference/projection_input_2025_B_reference.txt`: the interface file written by a separate writer (pure Python `Decimal` string formatting).
- Every reference file carries a header comment or companion `README.txt`: "Stand-in for SAS output. In a real migration this is the output of the SAS program on HQOCASAS1."

---

## 3. Item inventory (names used in the deck)

| Item | Type | Part / Demo | Purpose |
|---|---|---|---|
| `env_ds_osfi` | Environment | I · all | Pinned libraries (record exact versions in README): mlflow, flaml, lightgbm, scikit-learn, shap (optional), matplotlib, the `ds_helpers` and `oca_helpers` wheels |
| `lh_ds` | Lakehouse (schemas on) | I | `ds.loan_book`, `ds.loan_features`, `ds.loan_scores`, `ds.run_log`; shortcut to `lh_silver` |
| `nb_ds_00_generate_data` | Notebook (Spark) | prep | Builds `ds.loan_book` |
| `nb_ds_01_spark_ml` | Notebook (Spark) | Demo 1 | Spark ML baseline |
| `nb_ds_02_data_wrangler` | Notebook (Spark, pandas sample) | Demo 2 | Data Wrangler + `clean_loan_book()` |
| `nb_ds_03_mlflow_registry` | Notebook (Spark) | Demo 3 | Experiment comparison, register v1 |
| `nb_ds_04_automl_synapseml` | Notebook (Spark) | Demo 4 | FLAML AutoML, SynapseML LightGBM, register v2 |
| `nb_ds_05_batch_scoring` | Notebook (Spark) | Demo 5 | PREDICT into `ds.loan_scores` |
| `exp_ds_credit_risk` | ML experiment | Demos 1–4 | All runs |
| `ml_ds_credit_risk_pd` | ML model | Demos 3–5 | v1 candidate, v2 challenger |
| `pl_ds_monthly_scoring` | Pipeline | Demo 5 | score → check → notify |
| `lh_oca` | Lakehouse (schemas on) | II | `Files/raw`, `Files/outputs`, `Files/interface`, `Files/reference`; schemas `oca`, `ref` |
| `nb_sas_00_generate_data` | Notebook (Python) | prep | Files, ref tables, reference outputs |
| `nb_sas_01_import` | Notebook (Spark) | Demo 6 | Fixed-width + XPT → bronze |
| `nb_sas_02_validate` | Notebook (Spark) | Demo 7 | Rules → silver + rejects |
| `nb_sas_03_statistics` | Notebook (**Python**) | Demo 8 | Macro → function, stats, Excel |
| `nb_sas_04_projection` | Notebook (**Python**) | Demo 9 | NumPy projection, interface file |
| `nb_sas_05_reconcile` | Notebook (**Python**) | Demo 9 | Equality proof |
| `pl_oca_annual` | Pipeline | Demo 9 | import → validate → statistics → projection → reconcile |
| Delta tables | | II | `oca.bronze_earnings` (partitioned by record_year), `oca.bronze_cra`, `oca.silver_earnings`, `oca.dq_rejects`, `oca.dq_results`, `oca.gold_stats_by_prov_sex`, `oca.gold_projection`, `oca.run_log` |

---

## 4. Part I demos (9:30–10:30) · Fabric for Data Scientists

Each spec gives: deck slide · time on screen · cell plan · what the audience must see · acceptance checks · best practices it must show.

### Demo 1 · Notebooks and Spark ML · `nb_ds_01_spark_ml` · after slide 10 · 7 min
**Cell plan**
1. Code cell first (never a markdown first cell: lesson from Oct 20): imports, `SEED = 20261022`, `EXPERIMENT = "exp_ds_credit_risk"`.
2. Markdown banner (synthetic data) + one-line goal.
3. Parameter cell (toggle as parameters): `train_cutoff = "2024-01-01"`.
4. Read `ds.loan_book`; `display()` 10 rows; row count; default rate by product (quick bar chart).
5. Out-of-time split; log row counts and default rates for train and test.
6. Spark ML `Pipeline`: `Imputer` (annual_income, ltv, utilization, credit_limit) → `StringIndexer` + `OneHotEncoder` (province, product_type, employment_type, rate_type; `handleInvalid="keep"`) → `VectorAssembler` → `StandardScaler` → `LogisticRegression` (weightCol for class imbalance, `maxIter=50`).
7. `mlflow.set_experiment(EXPERIMENT)`; run name `lr_baseline_raw`; fit; evaluate on test with `ds_helpers.metrics.evaluate_binary` (AUC, PR-AUC, log loss, KS); `standard_tags()` (owner, purpose, data_version = Delta version of ds.loan_book, git_commit or "n/a", feature_set = "raw"); log ROC and calibration plots; log the model **with a signature**.
8. `log_stage()` after each stage → `ds.run_log`.

**Audience must see:** Environment `env_ds_osfi` attached · default lakehouse `lh_ds` · Spark session start · pipeline stages printed · run appearing in `exp_ds_credit_risk` without leaving the notebook.
**Acceptance:** test AUC between 0.70 and 0.85 (synthetic, intentionally imperfect) · run has the 5 standard tags · runtime < 3 min on F4.
**Best practices shown:** pinned Environment · fixed seed · out-of-time split · data version logged · logging every stage.

### Demo 2 · Data Wrangler · `nb_ds_02_data_wrangler` · after slide 11 · 6 min
Data Wrangler is interactive, so Copilot prepares the stage and the fallback.
**Cell plan**
1. Code cell: imports, seed.
2. Read a 50,000-row sample of `ds.loan_book` into **pandas** (`.sample(fraction, seed).toPandas()`), then `df_sample.head()` so the "Open in Data Wrangler" prompt appears under the cell.
3. Markdown: the five operations to apply live, in order: Drop duplicate rows → Strip whitespace (employment_type) → Convert text to lowercase (employment_type) → Fill missing values (annual_income, with the median shown in the Summary panel) → One-hot encode (product_type). Then: Find and replace `self-employed` → `self_employed`.
4. Empty cell where the live export lands (`clean_data(df)`).
5. **Fallback / source of truth:** `from ds_helpers.cleaning import clean_loan_book`: the same steps, written to match what Wrangler exports, with a docstring that says so. Assert that `clean_data(df_sample)` equals `clean_loan_book(df_sample)` (`pd.testing.assert_frame_equal`).
6. Apply to full data in Spark: `pandas_api` or a Spark re-implementation of `clean_loan_book` (Copilot writes `clean_loan_book_spark()` and a test that both agree on the sample); add engineered features (`income_to_balance`, `high_utilization = utilization > 0.9`, `months_on_book`); write `ds.loan_features` (overwrite, logged Delta version).
7. Re-run the Demo 1 pipeline on `ds.loan_features` as run `lr_wrangled` (feature_set = "wrangled_v1").

**Audience must see:** Summary panel (missing values, distributions) · preview before Apply · generated code panel · "Export to notebook" · original DataFrame untouched.
**Acceptance:** duplicates 0 after cleaning · employment_type has exactly 4 values · no missing annual_income · `lr_wrangled` beats `lr_baseline_raw` on test AUC (tune the generator if it doesn't).
**Best practices shown:** wrangle on a sample → export a function → same function at training and scoring · features stored as Delta, not CSV · exported code is committed to Git.

### Demo 3 · MLflow experiments and model registry · `nb_ds_03_mlflow_registry` + `exp_ds_credit_risk` UI · after slides 12–13 · 8 min
**Cell plan**
1. Code cell: `mlflow.search_runs(experiment_names=["exp_ds_credit_risk"])` → tidy table of run name, AUC, PR-AUC, KS, feature_set, data_version.
2. Pick the best run by test AUC (deterministic rule, printed).
3. Register it as `ml_ds_credit_risk_pd` (version 1) from the run, with signature present (assert it).
4. Set version tags: `validation_status = candidate`, `owner`, `intended_use = "training demo, synthetic data"`, `training_table = ds.loan_features@v<n>`.
5. Print the lineage: notebook → run ID → model version.

**Audience must see (UI):** experiment item list view → Compare runs (metrics chart) → open `lr_wrangled`: parameters, metrics, tags, artifacts (ROC, calibration) → ML model item `ml_ds_credit_risk_pd` v1 with its signature and tags.
**Acceptance:** v1 exists with signature and 4 tags; the run it points to has `data_version` and `git_commit` tags.
**Best practices shown:** one experiment per question · named runs · data version + code version logged · signature + validation-status tag.
**Verify in Fabric:** the workspace is on the latest ML tracking experience (MLflow 3) if you want to show LoggedModel; otherwise stay on the classic run → model flow (the deck works with both).

### Demo 4 · AutoML and SynapseML · `nb_ds_04_automl_synapseml` · after slide 14 · 6 min
**Cell plan**
1. Code cell: imports, seed, experiment.
2. FLAML AutoML on a pandas sample of `ds.loan_features` (≈ 100,000 rows, out-of-time split respected): `task="classification"`, `metric="roc_auc"`, `time_budget=120`, `seed=SEED`, `estimator_list=["lgbm", "xgboost", "rf", "lrl1"]`; parent run `automl_flaml_120s` with trials as nested runs; log best estimator, best config, test metrics. **Pre-run it**: live, show the result and one short re-run with `time_budget=30`.
3. SynapseML `LightGBMClassifier` on the full Spark DataFrame inside the same feature pipeline (`isUnbalance=True`, `numLeaves=31`, `learningRate=0.05`, `numIterations=300`, `seed`); `ComputeModelStatistics`; run `lgbm_synapseml_full`; feature importance plot as artifact.
4. Comparison table of all runs (baseline, wrangled, AutoML, SynapseML).
5. Register the best of AutoML/SynapseML as `ml_ds_credit_risk_pd` **version 2**, tag `validation_status = challenger`; print v1 vs v2 metrics side by side.
6. If you want to show real-time endpoints later: also log the FLAML best model as an **sklearn/lightgbm flavor** model (endpoints support scikit-learn, LightGBM, XGBoost, Keras; not the Spark flavor).

**Audience must see:** time budget honoured · nested trials in the experiment · distributed LightGBM on Spark · v1 vs v2 compare in the model item.
**Acceptance:** v2 beats v1 on test AUC; total live runtime < 3 min (AutoML pre-run).
**Best practices shown:** AutoML as a baseline with a capped budget · every trial logged · challenger reviewed before promotion.
**Verify in Fabric:** FLAML `use_spark=True` / `n_concurrent_trials` on F4 (leave off if it slows things down); MLflow flavor used when logging the SynapseML model (`mlflow.spark`) and that PREDICT accepts it.

### Demo 5 · Batch scoring · `nb_ds_05_batch_scoring` + `pl_ds_monthly_scoring` · after slide 15 · 6 min
**Cell plan**
1. Parameter cell: `model_name = "ml_ds_credit_risk_pd"`, `model_version = 2`, `score_date = "2025-12-31"`.
2. `MLFlowTransformer(inputCols=feature_cols, outputCol="pd_score", modelName=model_name, modelVersion=model_version)`.
3. Score `ds.loan_features`; add `model_name`, `model_version`, `score_date`, `scoring_run_id`, `risk_band` (A–E by PD cut-offs).
4. Write `ds.loan_scores` with `replaceWhere("score_date = '...'")`; run twice live to prove the row count does not double.
5. Summary: mean PD and count by province and risk band; PD distribution vs the previous score_date (simple drift check: population stability index helper, threshold 0.1 warn / 0.25 fail).
6. `log_stage()` and exit value for the pipeline.

**Pipeline `pl_ds_monthly_scoring`:** Notebook activity (`nb_ds_05_batch_scoring`, parameters) → If Condition on drift status → Teams or Outlook activity on failure / drift fail; monthly schedule (show it, don't wait for it).
**Audience must see:** ML model item → **Apply this model in wizard** → the generated notebook code (cancel before creating, or create a throwaway) · the curated notebook scoring with an explicit version · `ds.loan_scores` queried from the SQL analytics endpoint.
**Acceptance:** rerun leaves row count unchanged; every score row carries model version and score date.
**Best practices shown:** explicit model version · idempotent write · lineage columns · drift check · pipeline with alert.
**Optional (only if the tenant allows and time permits):** activate the v2 endpoint (sklearn/lightgbm flavor), **Preview predictions**, then **deactivate** (active endpoints consume capacity units).

---

## 5. Part II demos (10:30–11:30) · SAS to Python

Show the SAS reference program on the left (a markdown cell with the SAS code, or the `.sas` file in VS Code) and the Python on the right. SAS is never executed.

### SAS reference programs (`sas/`, realistic SAS 9.4 syntax, commented)
- `01_import.sas`: `LIBNAME`s; `DATA bronze.earnings; INFILE ... LRECL=53 TRUNCOVER; INPUT @1 person_id $10. @11 birth_year 4. ... @53 status $1.; RUN;` plus `PROC IMPORT` / `LIBNAME xport` read of `cra_2025.xpt`.
- `02_validate.sas`: DATA step with `IF ... THEN DO; rule = '...'; OUTPUT rejects; END; ELSE OUTPUT clean;` for each rule; PROC SQL duplicate check (`GROUP BY person_id, record_year HAVING COUNT(*) > 1`); `PROC FREQ` of rejects by rule. Include a rule written as `IF empl_earn < 0` so the missing-value behaviour is visible.
- `03_stats_macro.sas`: `%macro stats(year=, prog=);` with `PROC MEANS ... NWAY NOPRINT; CLASS province sex; VAR total_earn; OUTPUT OUT=...`, `PROC FREQ`, `PROC TRANSPOSE`, `PROC EXPORT ... DBMS=XLSX`; `%mend;` `%stats(year=2025, prog=cpp);`. Must match the macro on deck slide 25.
- `04_projection.sas`: DATA step with `ARRAY` and `DO year = 2026 TO 2035;` projecting contributions under scenario A and B, `ROUND(x, 0.01)`, and a `FILE ... ; PUT @1 ... ;` block writing the fixed-width interface file.

### Demo 6 · Import flat files and SAS datasets · `nb_sas_01_import` (Spark) · after slide 22 · 7 min
**Cell plan**
1. Code cell: imports, parameters `record_year = 2025`.
2. Markdown: `01_import.sas` INPUT statement.
3. Load `config/earnings_layout.json`; show the 1-based SAS positions converted to 0-based colspecs by `layout.py` (print the table).
4. **Sample path:** `pd.read_fwf(path, colspecs=..., names=..., dtype={"person_id": str, "province": str, "sex": str, "status": str}, nrows=10_000)`.
5. **Scale path:** `spark.read.text(...)` → `substring(value, start, length)` per field (1-based, like SAS) → `trim` → cast; blanks → null.
6. Write `oca.bronze_earnings` partitioned by `record_year`, `replaceWhere record_year = 2025`; log row count (must equal the file's line count).
7. Read `cra_2025.xpt` with `pd.read_sas(..., format="xport", encoding="latin-1")` (first show the bytes-without-encoding gotcha in one line); write `oca.bronze_cra`.

**Audience must see:** file landed as received in `Files/raw` · layout as data, not hard-coded · SAS 1-based vs Python 0-based · counts reconcile (file lines = table rows).
**Acceptance:** 1,000,000 rows (plus seeded duplicates) in bronze; partition 2025 present; XPT loads with string columns.
**Best practices shown:** land as received, then Delta · layout as configuration · partition by record_year · idempotent replaceWhere · row counts logged.

### Demo 7 · Validate: DATA step and PROC SQL in Python · `nb_sas_02_validate` (Spark) · after slides 23–24 · 7 min
**Cell plan**
1. Code cell; parameter `record_year`.
2. Markdown: `02_validate.sas`.
3. **Gotcha cell (pandas, 3 rows):** `x = [-5, NaN, 10]` → SAS `IF x < 0` flags rows 1 and 2; Python `x < 0` flags only row 1; `sas_lt()` from `sas_compat` reproduces SAS. One sentence on screen: "Decide which behaviour the rule intends, then test it."
4. Load `config/validation_rules.json` (rules as data): `neg_empl_earn`, `missing_empl_earn`, `birth_year_range`, `invalid_province` (anti-join to `ref.provinces`), `contrib_above_max` (join to `ref.plan_parameters`), `dup_person_year` (window `count(*) over (partition by person_id, record_year) > 1`, keep first by a deterministic order).
5. `apply_rules()` → `oca.silver_earnings` (clean, with `total_earn = sas_sum(empl_earn, self_earn)`) and `oca.dq_rejects` (row + `rule_name` + `run_id`), plus `oca.dq_results` (rule, count, threshold, status).
6. PROC FREQ equivalent: rejects by rule (`groupBy("rule_name").count()` and the pandas `value_counts()` version).
7. Control totals: bronze rows = silver rows + distinct rejected rows; print and assert.

**Audience must see:** the missing-value difference live · rules as a table · rejects carry the rule name · the control-total equation holds.
**Acceptance:** each seeded anomaly type is caught with the expected count (± 0); assertion passes.
**Best practices shown:** unit-tested SAS semantics · rules as data · quarantine with rule name · control totals at every stage.

### Demo 8 · Statistics: PROCs and macros as functions · `nb_sas_03_statistics` (**Python notebook**) · after slides 25–27 · 7 min
**Cell plan**
1. Code cell: imports (`pandas`, `duckdb`, `deltalake` or the Fabric-recommended Delta reader for Python notebooks), parameters `year = 2025`, `program = "cpp"`.
2. Markdown: `03_stats_macro.sas` (the `%stats` macro from slide 25).
3. **Copilot moment:** markdown with the prompt "Translate this SAS macro to a pandas function with type hints, a docstring and the same outputs; keep PROC MEANS N as a count of non-missing values." Use Copilot in the Fabric notebook live if it's enabled in the tenant; otherwise show a pre-captured screenshot of GitHub Copilot's draft. Then show the **reviewed** `build_statistics(year, program)` and say what the review changed.
4. Unit test cell: `build_statistics` on a 6-row hand-made DataFrame with a missing value → expected n, mean, sum (n counts non-missing, like PROC MEANS).
5. PROC MEANS → `groupby().agg()`; PROC FREQ → `pd.crosstab(province, sex)`; PROC TRANSPOSE → `pivot()` (provinces as rows, sex as columns).
6. Same statistic with **DuckDB SQL** over the Delta table to show PROC SQL moving almost unchanged.
7. Outputs: `oca.gold_stats_by_prov_sex` (Delta, overwrite for the year) and `Files/outputs/stats_2025.xlsx` (openpyxl; one sheet per table; header row frozen).
8. Show the Python notebook resource meter: 2 vCores / 16 GB is enough.

**Audience must see:** macro → function with docstring and test · Copilot draft vs reviewed code · Excel output in OneLake Files · small engine, low cost.
**Acceptance:** unit test passes; Excel opens with 3 sheets; DuckDB and pandas results equal.
**Best practices shown:** macros → tested functions · parameter cell · Copilot output reviewed, never trusted blindly · single-node engine for single-node work.

### Demo 9 · Project, export for Fortran, reconcile · `nb_sas_04_projection` + `nb_sas_05_reconcile` (**Python notebooks**) + `pl_oca_annual` · after slide 28 · 7 min
**`nb_sas_04_projection` cell plan**
1. Parameter cell: `record_year = 2025`, `scenario = "B"`, `horizon = 10`.
2. Markdown: `04_projection.sas` (ARRAY + DO loop).
3. Load silver aggregates by province × sex × age band and `ref.plan_parameters` (print the `is_illustrative` flag on screen).
4. NumPy vectorized 10-year projection of contributions (earnings growth assumption 3 %, illustrative) for scenario A and B; no Python loops over rows.
5. `oca.gold_projection` (overwrite for record_year + scenario).
6. Write `Files/interface/projection_input_2025_B.txt` with `fixed_width.write()` using `config/interface_layout.json` (right-aligned numerics, fixed decimals, record length checked on every line); trailer line with record count; print SHA-256.

**`nb_sas_05_reconcile` cell plan**
1. Control totals: Python stats vs `Files/reference/stats_2025_reference.csv` (stand-in for SAS output).
2. `pd.testing.assert_frame_equal(python, reference, check_exact=False, rtol=1e-9, atol=0.005)` after aligning keys; show a deliberately broken version first (Python `round()` instead of `round_half_up`) so the audience sees **which rows differ and why** (halves such as x.xx5), then the fixed version passing.
3. `compare_files()`: interface file vs `projection_input_2025_B_reference.txt` → byte-equal, same SHA-256, or first differing byte position.
4. Write a one-row reconciliation record (`oca.dq_results`): rows compared, max abs diff, file hash match, status PASS / FAIL.

**Pipeline `pl_oca_annual`:** parameters `record_year`, `scenario` → `nb_sas_01_import` → `nb_sas_02_validate` → `nb_sas_03_statistics` → `nb_sas_04_projection` → `nb_sas_05_reconcile`; on-failure path to a Teams or Outlook activity; show a completed run in the Monitoring hub (pre-run), trigger one live run with scenario B if time allows.
**Audience must see:** rounding difference caught by the test · byte-for-byte file proof · the whole annual flow as one parameterized pipeline.
**Acceptance:** reconciliation PASS after the fix; hashes match; pipeline run green.
**Best practices shown:** equality proven, not assumed · SAS rounding helper · byte-level checks for the Fortran interface · orchestrated, parameterized, alerting pipeline.

---

## 6. Shared helpers and tests (write these first, test locally with pytest)

| Helper | Contract | Tests that must exist |
|---|---|---|
| `sas_compat.round_half_up(x, ndigits)` | Rounds halves away from zero like SAS ROUND; vectorized for NumPy/pandas; uses `Decimal` or a tiny fuzz so float representation doesn't flip results | 2.5→3, −2.5→−3, 0.125→0.13, 1.005→1.01, 2.675→2.68 (SAS applies a small fuzz; confirm against a real SAS output when one is available) |
| `sas_compat.sas_sum(*cols)` | Row-wise sum ignoring missing; missing only if all inputs missing | (NaN, 1)→1; (NaN, NaN)→NaN |
| `sas_compat.sas_lt(x, y)` | SAS comparison semantics: missing < any number | NaN < 0 → True |
| `sas_compat.sort_like_sas(df, by)` | Missing first, stable sort | NaN sorts first |
| `sas_compat.sas_date_to_ts(n)` | Days since 1960-01-01 → Timestamp | 0 → 1960-01-01; 23742 → 2025-01-01 |
| `layout.to_colspecs(layout)` | 1-based start + length → 0-based half-open colspecs | @11 len 4 → (10, 14) |
| `fixed_width.write(df, layout, path)` | Every line exactly record length; numerics right-aligned with fixed decimals; raises on overflow | overflow raises; line length constant |
| `rules.apply_rules(df, rules)` | Returns clean, rejects (with rule_name); a row failing two rules appears twice in rejects, once in the distinct count | each seeded anomaly caught |
| `recon.compare_frames(a, b, keys, rtol, atol)` | Returns a diff report (rows only in a, only in b, value mismatches) | identical → empty report |
| `recon.compare_files(a, b)` | Byte equality, SHA-256 of each, first differing offset | one-byte change detected at the right offset |
| `ds_helpers.metrics.ks_statistic(y, p)` | Max distance between cumulative distributions of scores for positives and negatives | perfect separation → 1.0 |
| `ds_helpers.cleaning.clean_loan_book(df)` | Same steps as the Data Wrangler export | duplicates removed; 4 employment types; no missing income |

---

## 7. Build rules (best practices for everything Copilot writes)

**Notebooks**
- First cell is a code cell; second is the synthetic-data banner; a tagged parameter cell holds every value a pipeline may pass.
- Clear markdown headings that use the deck's words (Notebooks and Spark ML, Data Wrangler, MLflow experiments, …).
- Log every stage (`log_stage(stage, rows, seconds)`) to `ds.run_log` / `oca.run_log`: Spark errors often only say "statements failed".
- No secrets, keys or connection strings anywhere; Entra tokens through `notebookutils` if ever needed (`DefaultAzureCredential` does not work in Fabric notebooks). No hard-coded workspace or lakehouse IDs: use the default lakehouse and relative paths.
- No `%pip install` in demo notebooks: libraries come from `env_ds_osfi` (Spark) or the resources folder (Python notebooks).
- Fixed seeds everywhere; deterministic tie-breaks for duplicates.
- Idempotent writes: `replaceWhere` or overwrite by partition; running any notebook twice gives the same tables.
- Demo on scratch copies, never on tables another notebook depends on, unless the notebook owns them.
- Each notebook under 3 minutes on F4; heavy steps pre-run and their outputs kept.

**Models**
- Every run: run name + the five standard tags (owner, purpose, data_version, git_commit, feature_set).
- Every logged model has a signature. Every registered version has `validation_status`, `owner`, `intended_use`, `training_table`.
- Scoring always uses an explicit model version and writes model name, version, score date and run ID.

**SAS to Python**
- File layouts, validation rules and plan parameters live in config files or reference tables, not in code.
- SAS semantics (rounding, missing values, SUM, sorting, dates) only through `sas_compat`, never re-implemented inline.
- Reconciliation uses stated tolerances, printed on screen.
- The SAS programs in `sas/` are reference material: comment at the top "Reference only · not executed in this demo".

**Repo**
- `README.md` with: prerequisites, how to generate data, import order, how to reset (drop and recreate tables), exact library versions.
- `pytest` passes locally before anything is uploaded.
- Conventional names: `nb_`, `lh_`, `env_`, `exp_`, `ml_`, `pl_` (same scheme as Oct 20).

---

## 8. Rehearsal and fallback

| When | Do |
|---|---|
| Wednesday | Generate data, import notebooks, run all twelve top to bottom, run both pipelines once, capture screenshots of each key moment into `docs/screenshots/` |
| Wednesday | Time each demo against the deck (7 / 6 / 8 / 6 / 6 · 7 / 7 / 7 / 7 min); cut a step rather than overrun |
| Wednesday | Switch the validated "◆ In demo" items on deck slides 17 and 31 to "✓ Tested" |
| Thursday 9:00 | Start a Spark session in `nb_ds_01_spark_ml` (warm start); open browser tabs in demo order; check capacity is not throttled in the Capacity Metrics app |
| If a live step stalls | Scroll to the saved output of the pre-run cell and narrate it; never debug live |
| After the session | Deactivate any model endpoint; pause or scale down the capacity if it's dedicated to the demo |

Browser tab order: `nb_ds_01` · `nb_ds_02` · `exp_ds_credit_risk` · `ml_ds_credit_risk_pd` · `nb_ds_04` · `nb_ds_05` · `pl_ds_monthly_scoring` · `lh_oca` Files · `nb_sas_01` · `nb_sas_02` · `nb_sas_03` · `nb_sas_04` · `nb_sas_05` · `pl_oca_annual` (Monitoring hub).

---

## 9. Prompts to paste into GitHub Copilot (agent mode), in order

Put this file at `ds-sas/docs/demo-build-brief.md` first. Run one prompt at a time; review and test before the next.

**Prompt 1 · scaffold and helpers**
> Read `ds-sas/docs/demo-build-brief.md` in full. Create the folder structure in section 1. Implement every helper in section 6 (`src/ds_helpers`, `src/oca_helpers`) with type hints and docstrings, the three config files in section 2.2 and 5 (`earnings_layout.json`, `interface_layout.json`, `validation_rules.json`), and all pytest tests listed in section 6. Follow the build rules in section 7. Run pytest and fix until green. Do not create notebooks yet.

**Prompt 2 · synthetic data**
> Using section 2 of the brief, write `data_gen/gen_loan_book.py` and `data_gen/gen_oca_files.py` (seed 20261022, exact columns, distributions, seeded anomalies, the XPT v5 file, the illustrative plan parameters with `is_illustrative`, and the independent reference outputs built with DuckDB and `Decimal`). Then write `notebooks/nb_ds_00_generate_data.ipynb` (Spark) and `notebooks/nb_sas_00_generate_data.ipynb` (Python) that call them and write to `lh_ds` / `lh_oca` as specified. Add tests that check row counts, base default rate ≈ 3 %, anomaly counts and record length 53.

**Prompt 3 · Part I notebooks**
> Build `nb_ds_01_spark_ml`, `nb_ds_02_data_wrangler`, `nb_ds_03_mlflow_registry`, `nb_ds_04_automl_synapseml` and `nb_ds_05_batch_scoring` exactly as specified in section 4 (cell plans, names, tags, acceptance checks), plus `pipelines/pl_ds_monthly_scoring.md`. Use the helpers, follow section 7, keep each notebook under 3 minutes on an F4 capacity. List every point marked "Verify in Fabric" in a checklist at the end of README.md.

**Prompt 4 · Part II SAS programs and notebooks**
> Write the four SAS 9.4 reference programs in `sas/` as described in section 5 (realistic syntax, comments, "Reference only · not executed"). The `%stats` macro must match deck slide 25 exactly. Then build `nb_sas_01_import`, `nb_sas_02_validate` (Spark) and `nb_sas_03_statistics`, `nb_sas_04_projection`, `nb_sas_05_reconcile` (Python notebooks) exactly as specified in section 5, plus `pipelines/pl_oca_annual.md`. Each notebook shows the matching SAS program in a markdown cell before the Python. Include the deliberate wrong-rounding cell in `nb_sas_05_reconcile` and the missing-value gotcha cell in `nb_sas_02_validate`.

**Prompt 5 · runbook and self-review**
> Write `docs/runbook.md` (click-by-click for Demos 1–9 with the minute budget from section 8, what to say in one line per step, and the fallback for each) and `docs/rehearsal-checklist.md`. Then review the whole `ds-sas` folder against sections 0, 3 and 7 of the brief and list any gap (names, tags, signatures, idempotency, logging, secrets, seeds, timing) with the fix applied.
