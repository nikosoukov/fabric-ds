# Demo guide · Fabric for Data Scientists (Part I)

One page per demo, in the order of the deck. The notebooks carry the full explanation in their markdown cells (what each step does, how to read each
output, **Presenter cue** boxes). This guide is the running order, the numbers to expect, and what is **not** in a notebook: the clicks in the Fabric UI.

All numbers below come from the verified run in [`docs/evidence/`](evidence/) (the data and seeds are fixed, so they repeat exactly; only timings vary).
Synthetic data only: say so at the start.

## The story in one line

> **Which loans are likely to default in the next 12 months, and can we defend the model that says so?**
> One lake (`lh_ds`) → one notebook habit → everything tracked → a versioned model → scores as a Delta table.

## Before you present

1. Resume the capacity (`fabric64nsocdn`) and run `python -m deploy verify`: it should print `PASS: 33/33`.
2. Open the workspace `OSFI-DS-Demo` and, in this order, the tabs: `nb_ds_01_spark_ml` · `nb_ds_02_data_wrangler` · `exp_ds_credit_risk` · `ml_ds_credit_risk_pd` · `nb_ds_04_automl_synapseml` ·
   `nb_ds_05_batch_scoring` · `pl_ds_monthly_scoring` · the `lh_ds` SQL analytics endpoint.
3. Start a Spark session in `nb_ds_01_spark_ml` (warm start) so Demo 1 begins instantly.
4. The notebooks hold no saved outputs after a deploy. Either run each once beforehand (the output is then your fallback), or use the figures in this guide.
5. **If a live step stalls, scroll to the saved output and narrate it. Never debug live.**

## Demo 1 · Notebooks and Spark ML · `nb_ds_01_spark_ml` · 7 min (measured live path about 2 min)

| | |
|---|---|
| **Deck** | After the *Notebooks and Spark ML* slide |
| **Fabric features** | Spark notebook, Environment `env_ds_osfi`, default lakehouse `lh_ds`, Spark ML pipeline, an MLflow run appearing without leaving the notebook |
| **Live path** | Read `ds.loan_book` (500,000 loans) → rare events (about 3 % default, so accuracy is the wrong metric) → leakage check → out-of-time split (train before 2024, test from 2024) → one Spark ML pipeline → fit and score → log the run `lr_baseline_raw` |
| **Point at** | The Environment and default lakehouse in the explorer; the Spark session starting; the new run in `exp_ds_credit_risk` |
| **Numbers** | Out-of-time AUC **0.823** (band 0.70 to 0.85), calibration gap **0.0001**, five standard tags on the run |
| **Say** | "Start small. A baseline you understand is worth more than a clever model you cannot explain." |
| **Going deeper (not live)** | The same baseline in scikit-learn on a 10 % sample: start in Python, move to Spark when the data stops fitting |

## Demo 2 · Data Wrangler · `nb_ds_02_data_wrangler` · 6 min (live path about 2.7 min)

| | |
|---|---|
| **Deck** | After the *Data Wrangler* slide |
| **Fabric features** | Data Wrangler (visual profile, previewed operations, **exported code**), features stored as Delta |
| **Live path** | Take a 10 % pandas sample and print the "before" profile → **Data Wrangler click-through** → compare with the tested `clean_loan_book` → apply it to all 500,000 loans with `pandas_api()` → save `ds.loan_features` → retrain as `lr_wrangled` |
| **Numbers** | Before: duplicates, messy labels, missing income all non-zero. After: **497,500 rows** (2,500 duplicates removed), 4 employment values, 0 missing income. AUC **0.834** (lift **+0.011** over the baseline), calibrated |
| **Say** | "Data Wrangler does not hide the work. It writes the code, and you own it." |

**Click-path (cannot be automated): Data Wrangler**
1. In the cell that ends with `df_sample.head()`, choose **Open in Data Wrangler** under the output (or *Data → Data Wrangler* in the ribbon, then `df_sample`).
2. Show the **Summary** panel: missing values and distributions per column.
3. Apply, **in this order** (each shows a preview before you commit): *Drop duplicate rows* → *Strip whitespace* on `employment_type` → *Convert text to lowercase* on `employment_type` →
   *Find and replace* `self-employed` → `self_employed` → *Fill missing values* in `annual_income` with the median → *One-hot encode* `product_type`.
4. Show the **generated code** panel, then **Add code to notebook**. The function `clean_data(df)` lands in the empty cell below; the original `df_sample` is untouched.
5. Run the next cell: it compares your export with the library function and reports any difference (it never stops the notebook).

If you skip the tool, run the notebook as is: it uses `clean_loan_book`, which does exactly the same six steps.

## Demo 3 · MLflow experiments and model registry · `nb_ds_03_mlflow_registry` · 8 min (live path under 1 min of code)

| | |
|---|---|
| **Deck** | After the *MLflow experiments* and *Model registry* slides |
| **Fabric features** | ML experiment with **Compare runs**, ML model item, **versions, signatures, tags**, lineage |
| **Live path** | List every run → choose by a **written rule** (highest AUC of `lr_baseline_raw` and `lr_wrangled`, latest wins ties; chooses `lr_wrangled`) → register **v1** with a signature → tag it (`candidate`, owner, intended use, training table) → save the model card and the PD reference |
| **Numbers** | v1 = `lr_wrangled`, AUC **0.834**; exactly one version after a re-run (re-running never adds a version) |
| **Say** | "If you can't say which data and which code produced a model, you can't defend it. MLflow records both." |

**Click-path: the Fabric UI**
1. Open `exp_ds_credit_risk` → select the runs → **Compare runs**: chart the metrics.
2. Open the run `lr_wrangled`: parameters, metrics, **tags** (data version, git commit), artifacts (ROC and calibration plots, model).
3. Open the model item `ml_ds_credit_risk_pd` → **version 1**: its **signature**, its tags, the link back to the run.

## Demo 4 · AutoML and SynapseML · `nb_ds_04_automl_synapseml` · 6 min (live path about 1.5 min; the AutoML search is pre-run)

| | |
|---|---|
| **Deck** | After the *AutoML and SynapseML* slide |
| **Fabric features** | AutoML (FLAML) with a capped time budget, nested trials in MLflow, **distributed LightGBM (SynapseML)**, v1 vs v2 compare |
| **Live path** | Same features and split → AutoML result (pre-run: 120 s budget, 18 nested trials) → **LightGBM on all 400,000 training loans** → out-of-time metrics and AUC by province → log `lgbm_synapseml_full` with feature importance → written **promotion rule** → register **v2** as `challenger` |
| **Numbers** | LightGBM AUC **0.888** vs **0.834** for v1 (**+0.054**), calibration gap under 0.001; the rule says "eligible for independent review". **v1 stays `candidate`** |
| **Say** | "AutoML tells you how good 'good enough' is in two minutes. Then you decide what to put in production." and "A better AUC earns a review. It does not earn production." |
| **Live option** | Set `run_automl = False` to skip the 2-minute search and use the stored result, or set `automl_time_budget = 30` for a short re-run |

**Click-path: the Fabric UI**
1. In `exp_ds_credit_risk` expand the AutoML run to show the **nested trials**.
2. Open `ml_ds_credit_risk_pd` and **compare version 1 and version 2**; point at the tags (`candidate`, `challenger`).

## Demo 5 · Batch scoring · `nb_ds_05_batch_scoring` + `pl_ds_monthly_scoring` · 6 min (live path about 3 min)

| | |
|---|---|
| **Deck** | After the *Batch scoring* slide |
| **Fabric features** | **PREDICT** (`MLFlowTransformer`) and the **Apply this model** wizard, Delta output, the SQL analytics endpoint, a pipeline with a drift branch |
| **Live path** | Look up v2 (explicit version) → score all **497,500** loans with PREDICT → add lineage columns and risk bands → write `ds.loan_scores` with `replaceWhere` **twice** → scores by band and province → calibration → PSI drift check |
| **Numbers** | Count is **497,500 after both writes** (a re-run replaces, never duplicates); mean PD **0.0303** vs observed **0.0302**; PSI **0.030** on the newest 12 months of loans (status `ok`) |
| **Say** | "Scoring is just another Delta table. That is why BI and reconciliation work the same way as Tuesday." |

**Click-path: the Fabric UI**
1. Model item `ml_ds_credit_risk_pd` → **version 2** → **Apply this version → Apply this model in wizard**. Pick `ds.loan_features` as the input table: the columns **map automatically** because their
   names match the signature. Name an output table and look at the **generated notebook code**. Cancel (or create a throwaway).
2. Open the `lh_ds` **SQL analytics endpoint** and run the query printed in the notebook (scores by province and band): it is a plain T-SQL table.
3. Open `pl_ds_monthly_scoring`: show the notebook activity and its parameters (`model_version = 2`, `score_date`), the **If condition** on `drift_status`, and the alert branch. Show the schedule menu; do not wait for it.
4. To show the alert path: run the pipeline with `simulate_drift = true`. The drift status becomes `fail` and the run ends on the alert branch.

## Where to find the proof

* Acceptance results and timings: `docs/evidence/verify-*.json` (33 named checks, each with its detail).
* The design: `docs/superpowers/specs/`. The build plan: `docs/superpowers/plans/`.

## Differences from the deck (say them out loud, or edit the deck)

| Deck says | Reality here | Why |
|---|---|---|
| Slide 16: **F4** capacity in Canada Central | The demo runs on an **F64** in Canada Central | Your capacity. Same region |
| Slide 16: a shortcut to Tuesday's `lh_silver` | `lh_silver` is a **stand-in** in the same workspace (350,000 synthetic customers) | Tuesday's workspace is not here. The shortcut works the same way |
| Demo 1: the baseline is "logged automatically" | It is logged **explicitly** in one named run | MLflow autologging is switched off so the experiment holds only the runs we want, each with the five standard tags |
| Demo 4: "register the winner of AutoML and SynapseML" | The registered challenger is always the **SynapseML LightGBM** model. AutoML is the baseline to beat | AutoML trains on a 20 % sample; the LightGBM model trains on all data and is what PREDICT scores |
| Slide 14: PREDICT supports **Spark** models | In this environment PREDICT on a **Spark-flavour** model **hung** (cancelled after 17 minutes); on a **LightGBM-flavour** model it scores all 497,500 loans | So v2 is logged with the LightGBM flavour (the booster extracted from the SynapseML model, proven identical to the Spark model). v1 (Spark ML) is never scored with PREDICT. **Worth raising with the product team** |
| Demo 5: "alert on failure" | The alert branch is a placeholder **Fail** activity | A Teams or Outlook activity needs a connection created once in the workspace |
| Slides 17 and 31: "◆ In demo" | `verify` proves the items below, so they may read **Tested**; the rest stay "In demo" | See the next table |
| Model endpoints (real-time, preview) | Not demonstrated | Batch scoring covers the use case |

### Best-practice items proven by `verify`

| Item (deck slide *Best practices · data science*) | Proof |
|---|---|
| Pin libraries in an Environment | `env_ds_osfi` exists and every notebook runs on it |
| Fixed seeds; out-of-time test set | Fixed seed in every notebook; metrics measured on loans from 2024 |
| Log data version and Git commit with every run | `named_runs_have_standard_tags`, `v1_candidate_documented` |
| Features as Delta tables, not CSV exports | `loan_features_clean`, `model_inputs_are_doubles` |
| Shortcut to silver, don't copy | `nb_ds_00` reads the customer IDs through the `silver.customers` shortcut and asserts the join matches every loan (`loan_book_rows`) |
| One experiment per business question | `only_expected_experiment` |
| Signature + tags (owner, validation status) | `v1_candidate_documented`, `v2_challenger_scoreable` |
| AutoML as a baseline, reviewed like any model | `lightgbm_beats_logistic_regression`, the promotion rule in `nb_ds_04` |
| Score with an explicit model version | `loan_scores_single_run_and_lineage` (model v2 on every row) |
| Write version, score date, run ID; `replaceWhere` | `loan_scores_row_count_matches_features`, `loan_scores_single_run_and_lineage` |
| Schedule in a pipeline; alert on failure | `pl_ds_monthly_scoring` ran green. The alert is a placeholder |
| Monitor drift | `drift_status_ok_or_warn` |
| Document intended use and limits; independent review before production | The model card is saved with each version. The review itself is a human step |
| Notebooks in Git; no secrets in code | Not proven here. Connect Git integration yourself |
