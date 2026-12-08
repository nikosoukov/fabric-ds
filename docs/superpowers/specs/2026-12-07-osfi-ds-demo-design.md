# OSFI Fabric for Data Scientists: demo environment, design

Date: 2026-12-07 · Status: draft for approval · Author: Copilot, with Nicolas Soukoff

## 1. Intent and the why

Nicolas presents "Fabric for Data Scientists" to OSFI (Part I of the deck *Fabric Data Science and SAS to Python for OSFI, v2*: five live demos, 33 minutes, plus a best-practices slide). He needs:

1. A **new Fabric workspace** on his own F64 capacity that contains every item the five demos use, deployed by **one automated command** from a **new repository**.
2. Demos that are **robust** (they run green from a clean workspace, every time, and prove it) and **aligned with what a data scientist actually does and looks at**, in the **flow of the deck**.
3. **Rich markdown in every notebook**, so the notebook explains itself to a data scientist reading it and gives the presenter their cues.

The audience is mostly people without Fabric access today, so these are *demos, not labs*. Success means Nicolas can open a fresh workspace, run one command, rehearse the five demos in deck order, and trust the numbers on screen.

## 2. What Nicolas decided (his words)

- "Need to run it on my own capacity (F64). I need the deployment to run into my environment."
- "Duplicate a full new environment with a new repository ... deploy a new Workspace with all the demos, make them robust and more aligned with what a Data Scientist persona should see and work with. Provide more explanation in the md cells of each Notebook. All aligned with the pptx flow."
- "Only for Data scientists" (the SAS to Python half of the deck is out).
- About the manual `nb_ds_04` run in `OSFI-DS-SAS-Dev`: "ignore".

## 3. Goals, non-goals, anti-goals

**Goals**
- G1. One command builds the workspace and every Part I item, runs everything, and verifies it. Re-running is safe.
- G2. Items and tables use the deck's names so the deck's transitions ("open `nb_ds_01_spark_ml`...") work unchanged.
- G3. Every demo passes its acceptance checks on the F64 for real, including Demo 4 (v2 beats v1) and Demo 5 (idempotent scoring, drift check), the two gaps the earlier build left open.
- G4. A fresh reader (a data scientist, not the presenter) can follow each notebook from the markdown alone.
- G5. Synthetic data only, labelled as such in every notebook.

**Non-goals**
- Part II (SAS to Python, Demos 6 to 9, `lh_oca`, `nb_sas_*`, `pl_oca_annual`).
- Editing the deck. It is label-protected and was not requested. Differences between the deck and reality are reported, not patched (see section 8).
- GitHub remote, Fabric Git integration, Teams or Outlook alert connection, model endpoints (preview), capacity pause or resume.
- Any change to the existing `OSFI-DS-SAS-Dev` workspace or its running notebook.

**Anti-goals** (a "pass" that would still be a failure)
- Loosening or deleting an acceptance check to make it pass. Demo 4 is fixed in the data and the modelling, not in the threshold.
- A demo that only works because of hidden pre-run state that `up` and `run` do not create.
- Stray items left in his tenant (for example the auto-named experiment `nb_ds_04_automl_synapseml` that appears in `OSFI-DS-SAS-Dev` when a notebook trains without `mlflow.set_experiment`).
- Secrets, tokens or hard-coded workspace or lakehouse IDs in the repo.

## 4. Facts verified today

- Target capacity: `fabric64nsocdn`, F64, Canada Central, Active, tenant `ac1c9a59-3e53-4771-a9c3-bfe388f15572`, signed in through `az login` as the tenant admin. Canada Central matches the deck's architecture slide (which says F4).
- `ML experiment` and `ML model` items **cannot be created with a definition** and **do not support service principals**. They are created by running notebooks (MLflow) as a signed-in user. So the deploy must run as the user and must run the notebooks.
- `OSFI-DS-SAS-Dev` (workspace `a2e237c9-...`) already holds a Part I build with notebooks 00 to 05, an experiment and a model. It stays untouched. It is an example of the stray-experiment problem above.
- The earlier build (`C:\Github\ds-sas`, unmerged branch `nikosoukov-osfi-fabric-demo-build`) has proven mechanics worth keeping: an idempotent Python REST deploy driven by `az login`, a helpers wheel delivered through the Environment, `Files/code` for non-wheel code, retry logic, a per-demo spec (`docs/demo-build-brief.md`), a data generator, and unit tests. It also records what broke in Fabric (build log, section 5).
- Where that build stopped: Demo 4 failed (LightGBM AUC 0.8214 vs LR 0.8306), Demo 5 and the pipeline were never run, Part I was only proven in a different tenant on a trial capacity, notebooks had no saved outputs.
- Spark runtime 1.3 (Spark 3.5) in that build had: SynapseML 1.1.3, FLAML 2.7.0, LightGBM 4.3.0, SHAP 0.42.1, mlflow-skinny 2.12.2, scikit-learn 1.2.2.

### Source materials (my call)

- The per-demo spec, data specification and build rules are in `C:\Github\copilot-worktrees\ds-sas\nikosoukov-cautious-carnival\docs\demo-build-brief.md` (Nicolas's own file). The new repo gets a copy of its Part I sections under `docs/reference/` and treats them as the baseline spec; this design overrides it where the two differ.
- The deck is encrypted by a sensitivity label. Its text is **not** copied into the repo. It is read on demand through the user's own PowerPoint (read-only), only with his authorization. Everything the builder needs from it is already in the brief and this document (item names, demo order and timings, the notebook cell-order lessons, the ◆ best-practice items).

## 5. Approaches considered

1. **Reuse `ds-sas` in place** (strip Part II, retarget). Least work, but it keeps Part II baggage, shares a repo and history with the SAS half, and Nicolas asked for a new repository.
2. **Rebuild from the deck with `fabric-cicd`.** Clean, but `fabric-cicd` cannot create experiments or models, so it still needs a custom run-and-verify layer, and it would redo solved Fabric quirks.
3. **New repository seeded from the proven Part I mechanics, notebooks and data generator reworked. (Chosen.)** Copy (not fork history) the REST client, helpers, tests and Part I spec; drop Part II; rebuild the notebooks and the data design around the data-scientist storyline.

Nicolas chose option 3 ("new repository ... new workspace ... all the demos"). That reading of "duplicate" is my interpretation.

## 6. Design

### 6.1 Repository (my call: name and place)
`C:\Github\osfi-fabric-ds-demo`, local git, one initial commit, no remote. Layout:

```
config/        deploy.json (workspace name, capacity, runtime, notebook order)
data_gen/      loan-book generator (pure, seeded, unit-tested)
src/ds_helpers/ metrics, cleaning, tracking, run log, drift (PSI), model card
notebooks/     nb_ds_00 ... nb_ds_05 as percent-format .py sources (converted to .ipynb at deploy; diffable and contract-tested); ops/ holds the hidden verify notebook
pipelines/     pl_ds_monthly_scoring definition
deploy/        fabric_client, up, run, verify, reset, down, preflight
tests/         pytest for generator, helpers, notebook cell contract
docs/          README, demo-guide (per demo: deck slide, cues, expected numbers), evidence/
```

### 6.2 Workspace and items (names from the deck, slide "features to scores")

New workspace **`OSFI-DS-Demo`** (my call) on `fabric64nsocdn` (default: the only Active F-SKU capacity; override by config).

| Item | Type | Role |
|---|---|---|
| `env_ds_osfi` | Environment | Runtime 1.3, helpers wheel, pinned |
| `lh_silver` | Lakehouse (schemas on) | Stand-in for Tuesday's silver: `silver.customers` (350,000 synthetic IDs). In the **same** workspace (my call), so one workspace holds everything and `down` removes it cleanly |
| `lh_ds` | Lakehouse (schemas on) | `ds.loan_book`, `ds.loan_features`, `ds.loan_scores`, `ds.run_log`; **shortcut** to `lh_silver` customers |
| `nb_ds_00_generate_data` | Notebook (Spark) | Builds `ds.loan_book` (500,000 loans, seed 20261022) |
| `nb_ds_01_spark_ml` | Notebook (Spark) | Demo 1, 7 min |
| `nb_ds_02_data_wrangler` | Notebook (Spark + pandas sample) | Demo 2, 6 min |
| `nb_ds_03_mlflow_registry` | Notebook (Spark) | Demo 3, 8 min |
| `nb_ds_04_automl_synapseml` | Notebook (Spark) | Demo 4, 6 min |
| `nb_ds_05_batch_scoring` | Notebook (Spark) | Demo 5, 6 min |
| `exp_ds_credit_risk` | ML experiment | Created by the runs |
| `ml_ds_credit_risk_pd` | ML model | v1 candidate, v2 challenger |
| `pl_ds_monthly_scoring` | Pipeline | score, check drift, notify |

### 6.3 Deployment (one command)

`python -m deploy all` = `preflight` → `up` → `reset` → `run` → `verify`. Each also runs alone. `up` is idempotent: items are found by name and updated in place. `reset` deletes the demo tables and the `exp_ds_credit_risk` and `ml_ds_credit_risk_pd` **items** (the notebooks recreate them), so a second `all` ends in exactly the same state as the first: one set of runs, versions v1 and v2, no extras. Authentication is the current `az login` (user context, required by the ML items). No secret is read or stored.

- **preflight:** az signed in (prints tenant and user), capacity exists, is Active and large enough, user may create workspaces, no job already InProgress in the target workspace (the earlier build suffered overlapping runs).
- **up:** workspace, lakehouses, silver stand-in and shortcut, helpers wheel, environment (publish and wait), code upload, notebooks (with default lakehouse and environment attached), pipeline.
- **run:** execute `nb_ds_00` to `nb_ds_05` in order through the Jobs API, then the pipeline once. Sequential, with timeouts and clear failure messages. This creates the experiment, the model versions and the tables.
- **verify:** runs an ops notebook (`zz_verify_ds`, in a workspace folder `_ops` so the demo workspace root stays clean) that machine-checks every acceptance criterion in section 7 with Spark and MLflow, and writes `Files/verify/latest.json` to `lh_ds`. The deploy reads that file through OneLake (the Jobs API does not return notebook exit values), prints each check, adds job-duration timings, writes the evidence file under `docs/evidence/`, and exits non-zero on any failure.
- **reset:** drops the demo tables and deletes the experiment and model items so the demo can be replayed from zero (also used by `all`).
- **down:** deletes only the workspace whose name matches the config and that carries the deploy's marker description; asks for an explicit `--yes`.
- **Robustness rules:** retry with backoff on 429, 5xx and the transient 404 seen on environment-publish status; long-running operations polled to completion; capacity-not-active detected up front with an actionable message; no hard-coded IDs (resolved by name at run time, kept in a gitignored state file).

### 6.4 The storyline (what a data scientist sees)

One business question across all five notebooks: **"Which loans are likely to default in the next 12 months, and can we defend the model?"**

| Demo | Data scientist's job | Fabric capability on show | What the notebook adds beyond the earlier build (live-path safe) |
|---|---|---|---|
| 1 Notebooks and Spark ML | Frame the problem, build a defensible baseline | Python vs Spark notebooks, Environment, Spark ML pipeline, MLflow autologging | Target definition and class imbalance, why an out-of-time split, leakage check on features, metrics for rare events (AUC, PR-AUC, KS, calibration), one pipeline object for train and score |
| 2 Data Wrangler | Profile, clean, engineer features | Data Wrangler on a sample, exported function, features as Delta | Before/after profile, the function applied at training **and** scoring, measured lift of `lr_wrangled` over `lr_baseline_raw` |
| 3 MLflow and registry | Compare, choose, document, register | Experiments, compare runs, model item, signature, tags, lineage | Deterministic selection rule, model card (intended use, limits, data version), evidence trail notebook → run → version → scores |
| 4 AutoML and SynapseML | Beat the baseline, honestly | FLAML with a time budget, distributed LightGBM, nested runs | Champion/challenger comparison, stability by province and vintage, feature importance, explicit promotion rule |
| 5 Batch scoring | Operationalise safely | PREDICT, explicit version, `replaceWhere`, SQL analytics endpoint, pipeline | Calibration check (mean PD vs observed rate), risk bands, PSI drift check with warn/fail thresholds, idempotent rerun proof |

**Two tracks per notebook.** Headings mark a **▶ Live path** (fits the demo's time budget) and **➕ Going deeper** (extra cells a data scientist can read later; not run live).

### 6.5 Markdown standard for every notebook (the cell contract)

1. First cell is **code** (imports, seed, experiment, parameters); the deck teaches this lesson from Tuesday.
2. Banner: `SYNTHETIC DATA · for training only · no OSFI or OCA data`.
3. **Where this fits:** demo number, deck topic, time budget, Fabric feature on show, previous and next notebook.
4. **The question** this notebook answers, in data-scientist terms.
5. A markdown cell **before each code cell** says what the step does and why. A markdown cell **after each output that carries a message** says how to read it (what a good or bad value looks like).
6. **Presenter cue** cells ("Say / Point at / Click") in the deck's voice, kept visually distinct.
7. A **checkpoint** code cell asserts the acceptance criteria and prints them in plain language.
8. **Best practice shown** recap that names the matching ◆ items from the deck's best-practices slide, and a pointer to the next notebook.
9. Headings use the deck's words. English only (my call).
10. A pytest checks the contract (first cell code, banner present, markdown precedes code, checkpoint present).

### 6.6 Data and modelling decisions

- Same 500,000-row synthetic Canadian loan book as the deck and brief (columns, seeded dirty data, 2 % missing income, duplicates, employment variants, ~3 % default base rate, out-of-time split at 2024-01-01).
- **Demo 4 fix (my call):** make the default process contain **non-linear structure and interactions** (for example utilisation × DTI, thresholds on credit score, LTV × rate type) so gradient boosting legitimately outperforms logistic regression. The check "v2 beats v1 on out-of-time AUC" stays strict. Target: LR in 0.70 to 0.85 (as the brief requires), LightGBM at least 0.02 AUC higher.
- **Calibrated PDs (my call):** scores are named `pd_score`, so they must be probabilities. Class weights and `isUnbalance` distort them, so the builder either avoids them or recalibrates, and `verify` checks |mean PD − observed default rate| on the test set against a stated tolerance.
- Every run carries the five standard tags (owner, purpose, data_version, git_commit, feature_set); every model has a signature; every registered version has `validation_status`, `owner`, `intended_use`, `training_table`.
- Every notebook calls `mlflow.set_experiment("exp_ds_credit_risk")` before any fit, and `verify` fails if any other experiment exists.
- **Rehearsal re-runs (my call):** re-running a single notebook adds a normal MLflow run but never an extra model version. `nb_ds_03` registers v1 only if the model has no version; `nb_ds_04` registers v2 only if the model has exactly one; otherwise each prints the existing version and skips (a `force_register` parameter overrides). Demo 4's AutoML result is "pre-run" simply because `run` already executed `automl_flaml_120s`; the live 30-second re-run adds a run tagged `demo_rerun`. `verify` checks that the named runs exist, not that they are the only runs.
- **Promotion (my call):** Demo 4 prints an explicit rule (challenger beats the candidate by at least 0.01 out-of-time AUC, passes the calibration check, and is stable across provinces) and the result "eligible for independent review". It does **not** promote: v1 stays `candidate`, v2 stays `challenger`, matching the deck's "independent review before production". Demo 5 scores with **v2**, explicitly, as the deck's notes say.
- **Demo 5 scoring and drift (my call):** the data is one snapshot as of 2025-12-31, scored with parameter `score_date` (default 2025-12-31); "monthly" is the pipeline's schedule. A second `score_date` proves `replaceWhere` only touches its own partition. PSI compares the PD distribution of the scored book against the **development sample** (decile edges saved with the model version as an artifact), with thresholds 0.10 warn and 0.25 fail. The generator includes mild, deterministic vintage drift (credit scores and utilisation shift gradually by origination year) so the latest cohort lands in OK or WARN, never FAIL. `verify` accepts OK or WARN. The drift check lives inside `nb_ds_05`, which exits with a JSON value including `psi_status`.
- **`pl_ds_monthly_scoring` (my call):** Notebook activity (`nb_ds_05_batch_scoring`, parameters `score_date`, `model_version`) → If Condition on `psi_status == "FAIL"` → alert branch (a placeholder Fail activity carrying the message; the real Teams or Outlook activity needs a UI connection) → otherwise success. A `simulate_drift` parameter lets Nicolas show the alert branch; it is off by default so the run succeeds. The pipeline run counts as the **second scoring run** in the idempotency proof: `verify` asserts the row count after the pipeline run equals the count after the notebook run.
- **Calibration tolerance (my call):** |mean `pd_score` − observed default rate| ≤ 0.5 percentage point on the out-of-time test set.
- **Python vs Spark (my call):** the deck names only `nb_ds_01_spark_ml`, so there is no separate Python-runtime notebook. `nb_ds_01` has a ➕ Going deeper cell showing the same baseline with scikit-learn on a pandas sample, to support the deck's "start in Python, move to Spark" message.

## 7. Acceptance (checked by `verify`, not by eye)

- Workspace `OSFI-DS-Demo` exists on `fabric64nsocdn`; all items in 6.2 exist; no other experiment exists.
- `ds.loan_book` has 500,000 rows; `ds.loan_features` has no duplicates, 4 distinct `employment_type` values and no missing `annual_income`.
- Demo 1: `lr_baseline_raw` out-of-time AUC between 0.70 and 0.85 and 5 standard tags.
- Demo 2: `lr_wrangled` beats `lr_baseline_raw`.
- Demo 3: `ml_ds_credit_risk_pd` v1 has a signature and 4 tags; its run has `data_version` and `git_commit`.
- Demo 4: v2 exists, tagged `challenger`, and beats v1 on out-of-time AUC.
- Demo 5: `ds.loan_scores` row count is unchanged after a second run; every row carries model name, version, score date and run ID; PSI check produced a status; calibration within tolerance; `ds.loan_scores` answers a T-SQL query on the SQL analytics endpoint; the pipeline run succeeded.
- Timing: each notebook's **live path** within its deck budget on the F64 (7/6/8/6/6 min; Demo 4 with the AutoML result pre-run); reported, and the heavy step is flagged if it exceeds the budget.
- `python -m deploy all` from an empty tenant state succeeds end to end; a second `all` succeeds and ends in the same state (one set of runs, v1 and v2 only).
- `pytest` passes locally.

## 8. Things only Nicolas can do or decide (reported at the end, not blocked on)

- Data Wrangler and the "Apply this model" wizard are point-and-click: the repo supplies the equivalent code and a click-path in the demo guide.
- Differences between the deck and reality, reported not patched: the architecture slide says F4 (the demo runs on F64); the shortcut is to a stand-in `lh_silver`; the "In demo" markers on the best-practices slide can become "Tested" only for what `verify` proves.
- The pipeline's alert branch is a placeholder (Teams or Outlook needs a connection created in the UI).
- GitHub remote and Fabric Git integration are left for him to connect.
- The capacity is left in the state it is found in (the deploy needs it Active).

## 9. Constraints and risks

- The deploy needs the user's `az login` and a capacity that stays Active for roughly 30 to 45 minutes (environment publish about 5 minutes, runs about 15 to 25).
- Spark runtime is pinned to 1.3, which the earlier build verified. If Fabric retires it, the builder moves to the next supported runtime and re-verifies SynapseML LightGBM and PREDICT.
- Making the data richer must not push logistic regression outside 0.70 to 0.85 or break the base rate.

## 10. Left to the builder

Exact hyperparameters, plot choices, helper names and signatures, cell wording within the contract, how the Jobs API results are polled, how notebooks are imported (definition format), whether saved outputs can be embedded into the notebooks as a fallback (nice to have), the PSI bucket scheme, the calibration method, and the test layout.
