# OSFI · Fabric for Data Scientists · demo environment

Synthetic data only. This repository builds, runs and verifies, with **one command**, the workspace behind **Part I** of the session
*Fabric Data Science and SAS to Python for OSFI* (the five data-scientist demos). Part II (SAS to Python) is out of scope.

```powershell
az login                      # as a user who may create workspaces on the capacity
python -m deploy all          # about 45 to 60 minutes the first time
```

When it prints `PASS: 33/33 checks`, the workspace **`OSFI-DS-Demo`** holds every item of the five demos, all of them have run, and
the acceptance checks have passed against the live data. Then read [`docs/demo-guide.md`](docs/demo-guide.md).

## What you need

| Need | Detail |
|---|---|
| Azure CLI, signed in | `az login`. The deploy runs **as you**: ML experiments and models cannot be created by a service principal. No secret is read or stored. |
| A Fabric capacity that is **Active** | Default `fabric64nsocdn` (F64, Canada Central). Change it in `config/deploy.json` or with `OSFI_CAPACITY=<name or id>`. If it is paused, the deploy stops and says so. It never picks another capacity for you. |
| Python 3.11 | `python -m venv .venv`, then `.venv\Scripts\pip install -r requirements-dev.txt` and `pip install -e .` |
| ODBC Driver 18 for SQL Server | Only for the T-SQL check of the SQL analytics endpoint (`pyodbc` is in `requirements-dev.txt`). |

## What `python -m deploy all` does

| Stage | What happens |
|---|---|
| `preflight` | Prints who you are and the tenant, checks the capacity is Active, refuses to touch a workspace it did not create, and refuses to start while jobs are still running there (`--force` overrides). |
| `up` | Creates the workspace, the `_ops` folder, `lh_silver` and `lh_ds` (schemas on), the stand-in `silver.customers` table, the shortcut, the ML items, the Environment `env_ds_osfi` (published only when the code changed), the notebooks and the pipeline. Safe to repeat: items are found by name and updated in place. |
| `reset` | Deletes the ML experiment and model (permanently), recreates them empty, and drops the demo tables, so **every run starts from zero** and ends with exactly one set of runs and versions 1 and 2. |
| `run` | Runs `nb_ds_00` to `nb_ds_05` in order, then the pipeline `pl_ds_monthly_scoring`. Sequential, and it stops at the first failure with the notebook name and a link. |
| `verify` | Runs the ops notebook `zz_verify_ds` (data, MLflow, registry, scoring, drift, timing), checks the SQL analytics endpoint with real T-SQL, prints every check and writes `docs/evidence/verify-<time>.json`. Exit code 0 only if all pass. |

Each stage also runs alone:

| Command | Use |
|---|---|
| `python -m deploy preflight` | Who am I, is the capacity Active, what exists. Changes nothing. |
| `python -m deploy up [step ...]` | Build or update only. Steps: `workspace folder lakehouses ml_items silver shortcut env notebooks pipeline`. After editing a notebook run `python -m deploy up notebooks`. |
| `python -m deploy run [--only NAME]` | Run everything, or one notebook (`--only nb_ds_04_automl_synapseml`) or the pipeline (`--only pl_ds_monthly_scoring`). |
| `python -m deploy verify` | Re-check the workspace without re-running anything. |
| `python -m deploy reset` | Replay the demos from zero (ML items and tables only). |
| `python -m deploy down --yes` | Delete the whole workspace, **only if** it carries this deploy's marker. |

## What it builds

| Item | Type | Role |
|---|---|---|
| `env_ds_osfi` | Environment | Spark runtime 1.3 and the `ds_helpers` library (tested code shared by the notebooks) |
| `lh_silver` | Lakehouse | Stand-in for Tuesday's silver layer: `silver.customers` (350,000 synthetic customers) |
| `lh_ds` | Lakehouse | `ds.loan_book`, `ds.loan_features`, `ds.loan_scores`, `ds.run_log`; **shortcut** `silver.customers` → `lh_silver` |
| `nb_ds_00_generate_data` | Notebook | Setup: builds the 500,000-loan synthetic book |
| `nb_ds_01_spark_ml` | Notebook | **Demo 1** Notebooks and Spark ML |
| `nb_ds_02_data_wrangler` | Notebook | **Demo 2** Data Wrangler |
| `nb_ds_03_mlflow_registry` | Notebook | **Demo 3** MLflow experiments and model registry |
| `nb_ds_04_automl_synapseml` | Notebook | **Demo 4** AutoML and SynapseML |
| `nb_ds_05_batch_scoring` | Notebook | **Demo 5** Batch scoring |
| `exp_ds_credit_risk` | ML experiment | Every run of every demo |
| `ml_ds_credit_risk_pd` | ML model | v1 `candidate` (Spark ML), v2 `challenger` (LightGBM) |
| `pl_ds_monthly_scoring` | Pipeline | Notebook activity → drift check → alert branch |
| `_ops/zz_verify_ds` | Notebook | The acceptance checks (not part of the demo) |

## Data, runs and tests

* **Data:** `data_gen/loan_book.py` writes the synthetic loan book (seed `20261022`): about 3 % default rate, planted duplicates, missing income, messy labels,
  non-linear risk, and a mild drift in credit scores and utilisation for loans originated after 2021. `python -m pytest` checks all of that locally.
* **Notebooks** are written as percent-format `.py` files in `notebooks/` and `ops/`, and converted to `.ipynb` at deploy time. A test enforces the **cell contract** on every
  one (code-first bootstrap cell, synthetic-data banner, markdown before each code cell, presenter cues, checkpoint cell, closing recap).
* **Tests:** `.venv\Scripts\python -m pytest -q` (about 1 minute, no Fabric needed).

## Replay and cleanup

* Replay the demos from zero: `python -m deploy reset` then `python -m deploy run` (or simply `python -m deploy all`).
* The deploy **leaves the capacity as it finds it**. Fabric bills while a capacity is running; pause it when you are done.
* Remove everything: `python -m deploy down --yes`.

## Troubleshooting

| You see | Cause and fix |
|---|---|
| `capacity '…' is Paused` / `Inactive` | Resume the capacity in the Azure portal (or `az resource invoke-action --action resume`), then retry. |
| `jobs are still running in 'OSFI-DS-Demo'` | Another run is active. Wait for it, or add `--force`. |
| `workspace '…' exists but is not managed by this deploy` | A workspace with that name was not created here. Rename yours or change `workspace` in `config/deploy.json`. |
| `ItemDisplayNameNotAvailableYet` during `reset` | Fabric frees a permanently deleted item's name after a few minutes. The deploy waits up to 25 minutes by itself. |
| `PERMISSION_DENIED` from `mlflow.set_experiment` | A deleted experiment name cannot be recreated implicitly. `reset` and `up` create the items through the API, which avoids it. |
| A notebook run says `System cancelled the Spark session due to statement execution failures` | The Jobs API hides the real error. Open the link printed with the failure, or open the notebook in Fabric and run it to see the failing cell. |
| `sql_analytics_endpoint_serves_scores` fails | Check ODBC Driver 18 and `pyodbc` are installed. The endpoint syncs a little after writes; the check waits up to 5 minutes. |

## Not done for you

* Git integration with GitHub (connect the workspace in **Workspace settings → Git integration**).
* The Teams or Outlook alert in `pl_ds_monthly_scoring`: it needs a connection created once in the workspace, so the alert branch is a placeholder **Fail** activity.
* Model endpoints (real-time scoring, preview): not part of these demos.
* Pausing the capacity when you finish.

## Layout

```
config/       deploy.json (workspace, capacity, runtime)
data_gen/     synthetic loan book and the stand-in silver customers
src/ds_helpers/   metrics, drift (PSI), features, registry, promotion rule, model card, cleaning, logging helpers (shipped in the Environment)
notebooks/    the five demos and the setup notebook, as percent-format sources
ops/          zz_verify_ds (acceptance checks)
deploy/       client, preflight, up, reset, run, verify, down, full
tests/        pytest (no Fabric needed)
docs/         demo-guide.md, evidence/, the design, the plan and the source brief
```
