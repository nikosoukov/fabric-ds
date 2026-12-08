# OSFI Fabric for Data Scientists Demo Environment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A new repository whose one command (`python -m deploy all`) builds the workspace `OSFI-DS-Demo` on Nicolas's F64, runs the five data-science demos end to end, and proves every acceptance check.

**Architecture:** Python REST deploy (user `az login`) creates items; notebooks are authored as percent-format `.py`, converted to `.ipynb`, and contract-tested; shared logic lives in a tested `ds_helpers` wheel delivered through the Environment; an ops notebook runs the acceptance checks inside Fabric and the deploy reads its result file.

**Tech Stack:** Python 3.11, pytest, requests, pandas/numpy/scikit-learn/lightgbm (local tests), deltalake, Fabric REST + OneLake DFS, Fabric Spark runtime 1.3 (SynapseML, FLAML, MLflow).

**Spec:** `docs/superpowers/specs/2026-12-07-osfi-ds-demo-design.md` (copy at `c:\Users\nsoukoff\.copilot\session-state\644a6d31-0e39-4a71-a213-acef9ee8b94d\files\2026-12-07-osfi-ds-demo-design.md`). Per-demo cell plans: `docs/reference/demo-build-brief.md` (Part I sections 0, 2.1, 3, 4, 6, 7, 8), referred to below as "the brief". Where this plan or the spec differs from the brief, the spec wins.

## Global Constraints

- Repo `C:\Github\osfi-fabric-ds-demo`, local git only, no remote. Commit trailer: `Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>`.
- Target workspace `OSFI-DS-Demo`, capacity `fabric64nsocdn` (F64, Canada Central, must be Active), Spark runtime `1.3`. Live commands touch **only** `OSFI-DS-Demo`; never `OSFI-DS-SAS-Dev`.
- Item names exactly: `env_ds_osfi`, `lh_silver`, `lh_ds`, `nb_ds_00_generate_data`, `nb_ds_01_spark_ml`, `nb_ds_02_data_wrangler`, `nb_ds_03_mlflow_registry`, `nb_ds_04_automl_synapseml`, `nb_ds_05_batch_scoring`, `exp_ds_credit_risk`, `ml_ds_credit_risk_pd`, `pl_ds_monthly_scoring`; ops notebook `zz_verify_ds` in folder `_ops`. Tables `ds.loan_book`, `ds.loan_features`, `ds.loan_scores`, `ds.run_log`; shortcut `lh_ds/Tables/silver/customers` → `lh_silver`.
- Data: 500,000 loans, seed `20261022`, default base rate ≈ 3 %, out-of-time split train `origination_date < 2024-01-01`, as-of `2025-12-31`.
- Thresholds: LR baseline AUC in [0.70, 0.85]; LightGBM ≥ LR + 0.02 AUC; promotion needs ≥ 0.01 AUC gain; calibration gap |mean PD − observed rate| ≤ 0.005; PSI warn 0.10, fail 0.25 (generated data must land in OK or WARN). **Never loosen a threshold to pass; fix the data or the model.**
- Live-path budgets (min): Demo 1 = 7, 2 = 6, 3 = 8, 4 = 6 (AutoML pre-run excluded), 5 = 6.
- Every notebook: first cell is code and contains `mlflow.set_experiment("exp_ds_credit_risk")` when it uses MLflow; second cell is the banner `SYNTHETIC DATA · for training only · no OSFI or OCA data`; English; no `%pip`, no secrets, no GUIDs or workspace IDs.
- Run tags on every run: `owner, purpose, data_version, git_commit, feature_set`; every logged model has a signature; every registered version has `validation_status, owner, intended_use, training_table`.
- Re-running one notebook never creates an extra model version (`register_once`). `deploy all` resets ML items and demo tables first.
- Live runs are sequential (one notebook at a time); preflight refuses to start if a job is InProgress in the target workspace unless `--force`.

## Review Focus

1. **Capacity paused or missing** → preflight fails fast naming the state; `run` never hangs (tests in Tasks 5 and 7).
2. **A job already InProgress in the workspace** (the situation in `OSFI-DS-SAS-Dev` today) → preflight refuses without `--force` (Task 5).
3. **Stray auto-named experiment** (root cause in the old build: `mlflow.start_run` before `set_experiment`) → contract test on cell 0 (Task 4) and a `verify` check that only `exp_ds_credit_risk` exists (Task 14).
4. **SQL analytics endpoint sync lag** right after writing `ds.loan_scores` → `verify` polls with a timeout instead of failing at once (Tasks 3, 14).
5. **`down` or `reset` aimed at the wrong workspace** → `down` refuses a workspace without the deploy's marker description (Task 6).

---

## File Structure

```
pyproject.toml  requirements-dev.txt  .gitignore  README.md
config/deploy.json
data_gen/__init__.py  data_gen/loan_book.py
src/ds_helpers/{__init__,metrics,drift,cleaning,tracking,runlog,registry,promotion,model_card,retry}.py
tools/nbbuild.py                      # percent .py -> Cell list -> .ipynb ; contract rules
notebooks/nb_ds_00..05_*.py           # percent-format sources
ops/zz_verify_ds.py
deploy/{__init__,__main__,client,config,state,preflight,build,up,run,reset,down,verify}.py
tests/...  docs/{reference,superpowers/{specs,plans},evidence,demo-guide.md}
```

---

### Task 1: Repository scaffold and source documents

**Files:** Create repo `C:\Github\osfi-fabric-ds-demo` with `pyproject.toml` (package `ds_helpers` from `src/`, plus `data_gen`; wheel name `ds_helpers-*.whl`), `requirements-dev.txt` (pytest, numpy, pandas, scikit-learn, lightgbm, matplotlib, pyarrow, deltalake, requests), `.gitignore` (`.venv`, `dist`, `build`, `deploy/.state.json`, `__pycache__`), `tests/test_smoke.py`. Copy the brief to `docs/reference/demo-build-brief.md` and the design and this plan into `docs/superpowers/specs|plans/`.

**Interfaces:** Produces the importable packages `ds_helpers` and `data_gen`, and a working `.venv`.

- [ ] **Step 1:** `git init`, create the venv, `pip install -e . -r requirements-dev.txt`.
- [ ] **Step 2:** Write `tests/test_smoke.py::test_packages_import` (`import ds_helpers, data_gen`). Run `pytest -q`; expect 1 passed.
- [ ] **Step 3:** Commit `chore: scaffold repo and source documents`.

### Task 2: Loan-book generator with non-linear signal and vintage drift

**Files:** Create `data_gen/loan_book.py`; Test `tests/test_loan_book.py`, `tests/conftest.py`. Port columns, distributions and seeded issues from the old `gen_loan_book.py` (brief §2.1); read it at `C:\Github\copilot-worktrees\ds-sas\nikosoukov-cautious-carnival\data_gen\gen_loan_book.py`.

**Interfaces:**
- Produces `generate_loan_book(n: int = 500_000, seed: int = 20261022, customer_ids: np.ndarray | None = None) -> pd.DataFrame` (19 columns of brief §2.1, same order); `generate_silver_customers(n: int = 350_000, seed: int = 20261022) -> pd.DataFrame` with `customer_id, customer_since, segment` (port from the old `step_silver`); constants `SEED, DEFAULT_ROWS, TRAIN_CUTOFF, AS_OF_DATE`.
- `tests/conftest.py` provides session fixture `book` (full 500,000 rows) and helpers `raw_features(df)` and `wrangled_features(df)` (raw columns; plus `income_to_balance`, `high_utilization`, `high_ltv` after the cleaning steps) returning `(X, y, is_train)` for scikit-learn.

- [ ] **Step 1: Write the failing tests** in `tests/test_loan_book.py`:
  - `test_schema_and_rows`: 500,000 rows, 19 columns.
  - `test_seeded_issues`: `drop_duplicates` removes exactly 2,500 rows; missing `annual_income` within 2 % ± 0.3 pp; employment variants (`"Salaried "`, `"SALARIED"`, `"Self-Employed"` and the other dirty forms) ≈ 3 % ± 0.4 pp; negative balances ≈ 0.1 % ± 0.03 pp.
  - `test_base_rate`: overall `default_12m` mean in [0.027, 0.033].
  - `test_lr_baseline_auc_band`: out-of-time scikit-learn LR on `raw_features` has AUC in [0.70, 0.85].
  - `test_wrangled_features_add_lift`: LR AUC on `wrangled_features` ≥ raw AUC + 0.005.
  - `test_lightgbm_beats_lr`: LightGBM AUC on `wrangled_features` ≥ LR-wrangled AUC + 0.02.
  - `test_latest_cohort_drift_in_band`: PSI (use `data_gen`-independent sklearn LR scores) of the cohort originated on or after 2024-07-01 against the train sample is ≥ 0.05 and < 0.25.
  - `test_deterministic`: two calls with the same seed and `n=20_000` are equal.
- [ ] **Step 2:** Run `pytest tests/test_loan_book.py -q`; expect failures (module missing).
- [ ] **Step 3: Implement** the generator. Base it on the old code, then add (a) non-linear terms to the default logit: a utilisation × DTI interaction, a hinge on credit score below 620, an LTV-flag × variable-rate-type interaction; (b) gradual vintage drift: credit-score mean and utilisation shift a little per origination year from 2022. Calibrate the intercept to the 3 % base rate (keep the bisection). **Tune the new coefficients, `NOISE_SD` and drift size until every test above passes; do not edit the test thresholds.** Keep `customer_ids` sampling for the silver join.
- [ ] **Step 4:** Run `pytest tests/test_loan_book.py -q`; expect all passed (allow a few minutes for the full-size fixture).
- [ ] **Step 5:** Commit `feat: loan-book generator with non-linear signal and vintage drift`.

### Task 3: Helpers (ports and new)

**Files:** Create `src/ds_helpers/{metrics,drift,cleaning,tracking,runlog,registry,promotion,model_card,retry}.py`; Tests `tests/test_helpers_*.py`. Port `cleaning.py`, `tracking.py`, `runlog.py` and `metrics.py` from `C:\Github\copilot-worktrees\ds-sas\nikosoukov-cautious-carnival\src\ds_helpers\` together with their tests in `tests\test_ds_helpers.py`.

**Interfaces:**
- `metrics`: `ks_statistic(y_true, y_score) -> float`; `evaluate_binary(y_true, y_score) -> dict` (keys `auc, pr_auc, log_loss, ks, n, base_rate`, plus `calibration_gap`); `calibration_gap(y_true, y_score) -> float` (= |mean score − mean label|); `auc_by_group(y_true, y_score, groups, min_n: int = 2000) -> dict[str, float]`.
- `drift`: `psi_edges(reference, bins: int = 10) -> list[float]` (inner quantile edges); `psi_from_edges(edges: Sequence[float], actual) -> float`; `drift_status(psi: float, warn: float = 0.10, fail: float = 0.25) -> str` returning `"ok" | "warn" | "fail"`.
- `registry`: `register_once(list_versions: Callable[[], list[int]], register: Callable[[], int], expect_versions: int, force: bool = False) -> tuple[int, bool]`; returns `(version, created)`. Registers only when the current count equals `expect_versions`; if the count is larger, returns the existing version number `expect_versions + 1` without registering; if smaller, raises `RuntimeError("register v1 first")`.
- `promotion`: `promotion_decision(candidate: dict, challenger: dict, min_auc_gain: float = 0.01, max_calibration_gap: float = 0.005, province_tolerance: float = 0.005) -> dict` with keys `eligible: bool`, `reasons: list[str]`; inputs carry `auc`, `calibration_gap`, `auc_by_province`.
- `model_card`: `build_model_card(*, model_name, version, intended_use, limitations: list[str], training_table, data_version, metrics: dict, owner) -> dict`; `render_model_card_md(card: dict) -> str`.
- `runlog`: `log_stage(stage, rows, seconds, sink, *, run_id="n/a", notebook="n/a", live=True) -> dict` (adds `notebook` and `live` fields); `list_sink`, `spark_sink(spark, table)`, `delta_sink(path)`.
- `retry`: `wait_until(fn: Callable[[], bool], timeout: float, interval: float, sleep: Callable[[float], None] = time.sleep) -> bool`.
- `cleaning.clean_loan_book(df)` and `tracking.standard_tags / log_eval_plots / log_importance_plot` unchanged from the old code.

- [ ] **Step 1: Write the failing tests** (pure, no Spark/MLflow): `test_calibration_gap_zero_for_perfectly_calibrated`; `test_auc_by_group_skips_small_groups`; `test_psi_identical_is_zero` and `test_psi_shifted_exceeds_warn`; `test_drift_status_boundaries` (0.09→ok, 0.10→warn, 0.25→fail); `test_register_once_creates_when_count_matches`, `test_register_once_skips_when_extra_version_exists`, `test_register_once_raises_if_earlier_version_missing`, `test_register_once_force_registers`; `test_promotion_requires_gain_calibration_and_provinces` (three failing reasons, one passing case); `test_model_card_has_required_sections`; `test_log_stage_has_notebook_and_live`; `test_wait_until_retries_then_succeeds` and `test_wait_until_times_out` (fake `sleep`). Keep all ported tests.
- [ ] **Step 2:** Run `pytest tests -q -k helpers`; expect failures.
- [ ] **Step 3:** Implement each function per its signature (NumPy/scikit-learn only; MLflow and matplotlib imported inside functions).
- [ ] **Step 4:** Run `pytest tests -q`; expect all passed.
- [ ] **Step 5:** Commit `feat: ds_helpers (metrics, drift, registry, promotion, model card)`.

### Task 4: Notebook toolchain and the cell contract

**Files:** Create `tools/nbbuild.py`; Test `tests/test_nbbuild.py`, `tests/test_notebook_contract.py`.

**Interfaces:**
- `Cell(kind: str, source: str, tags: list[str])` dataclass.
- `parse_percent(text: str) -> list[Cell]`: `# %% [markdown]` blocks (lines prefixed `# `), `# %%` code blocks, optional `tags=["parameters"]`.
- `to_ipynb(cells: list[Cell], *, lakehouse: dict | None, environment: dict | None) -> dict`: Spark kernel metadata, default lakehouse and environment dependencies (copy the shape of the old `notebook_bytes` in `deploy.py`).
- `contract_violations(cells: list[Cell], name: str) -> list[str]`; rules: (1) cell 0 is code; if the notebook imports `mlflow` it contains `mlflow.set_experiment("exp_ds_credit_risk")`; (2) cell 1 is the exact banner; (3) markdown headings `Where this fits` and `The question` (notebooks 01-05), `Live path` and `Going deeper (not run live)` (01-05); (4) every code cell after cell 0 is directly preceded by a markdown cell; (5) at least one `Presenter cue` markdown cell (01-05); (6) a code cell tagged `checkpoint`; (7) last cell is markdown containing `Best practice shown` and `Next:`; (8) no `%pip`, `DefaultAzureCredential`, GUID pattern or `abfss://`; (9) at least 350 markdown words for notebooks 01-05.

- [ ] **Step 1: Write the failing tests:** `test_parse_percent_roundtrip_tags`, `test_to_ipynb_attaches_lakehouse_and_env`, and one `test_rule_<n>_detects_violation` per rule using small in-memory cells. `test_notebook_contract.py` parametrises over `notebooks/*.py` and `ops/*.py` (skipped when none exist) asserting `contract_violations == []`.
- [ ] **Step 2:** Run `pytest tests/test_nbbuild.py -q`; expect failures.
- [ ] **Step 3:** Implement per the signatures. Ops notebooks skip rules 3, 5, 9.
- [ ] **Step 4:** Run `pytest tests -q`; expect all passed.
- [ ] **Step 5:** Commit `feat: notebook toolchain and cell contract`.

### Task 5: Fabric client, config, preflight

**Files:** Create `deploy/{__init__,client,config,state,preflight}.py`, `config/deploy.json`; Test `tests/test_client.py`, `tests/test_preflight.py`. Port `Fabric` from the old `deploy/fabric_client.py` (token via `az`, retry on 429/5xx, LRO polling, `ensure_workspace`, `ensure_item`, `run_job`, OneLake helpers).

**Interfaces:**
- `client.Fabric(log=print)` with the old methods plus: `ensure_folder(ws: str, name: str) -> dict`; `delete_workspace(ws: str) -> None`; `job_instances(ws: str, item_id: str) -> list[dict]`; `get(...)` retries a transient 404 up to 5 times when called with `retry_404=True` (used for environment publish status).
- `config.Config` dataclass (`workspace="OSFI-DS-Demo"`, `capacity="fabric64nsocdn"`, `runtime="1.3"`, `spark_node="medium"`, `notebooks: list[str]` in run order, `marker="osfi-ds-demo:managed"`); `load_config(path: Path, env: Mapping[str, str]) -> Config` (env override `OSFI_CAPACITY`, `OSFI_WORKSPACE`).
- `state.load_state() / save_state(st)` → `deploy/.state.json`.
- `preflight.pick_capacity(capacities: list[dict], preferred: str | None) -> dict` (preferred by name or id, must be `Active`; otherwise the Active F-SKU with the most CUs; else raises `FabricError` listing each capacity's state); `preflight.busy_jobs(fc, ws_id) -> list[str]`; `preflight.run(fc, cfg, force: bool = False) -> dict`.

- [ ] **Step 1: Write the failing tests** with a fake session: `test_request_retries_429_then_succeeds`; `test_lro_polls_until_succeeded`; `test_ensure_item_returns_existing_without_create`; `test_transient_404_retried_then_raises_after_five`; `test_pick_capacity_prefers_named_active`; `test_pick_capacity_rejects_paused_with_state_in_message`; `test_pick_capacity_falls_back_to_largest_active_f_sku`; `test_preflight_refuses_when_job_in_progress` and `test_preflight_force_allows`.
- [ ] **Step 2:** Run `pytest tests/test_client.py tests/test_preflight.py -q`; expect failures.
- [ ] **Step 3:** Implement per the signatures.
- [ ] **Step 4:** Run `pytest tests -q`; expect all passed.
- [ ] **Step 5:** Live check (read-only): `python -c "from deploy.client import Fabric; from deploy.preflight import pick_capacity; fc=Fabric(); print(pick_capacity(fc.list('/capacities'), 'fabric64nsocdn')['displayName'])"`; expect `fabric64nsocdn`.
- [ ] **Step 6:** Commit `feat: fabric client, config, preflight`.

### Task 6: Builders and the `up`, `reset`, `down` commands

**Files:** Create `deploy/{build,up,reset,down,__main__}.py`; Test `tests/test_build.py`, `tests/test_down.py`.

**Interfaces:**
- `build.wheel_path() -> Path` (`pip wheel . --no-deps -w dist`, newest wheel); `build.env_definition(wheel: Path, runtime: str, spark_node: str) -> dict` (custom library plus `Setting/Sparkcompute.yml` with `runtime_version`; node sizes small 4 cores/2 executors, medium 8 cores/3 executors; port from the old `SPARK_COMPUTE`); `build.notebook_definition(py_path: Path, st: dict, spark: bool = True) -> dict` (parse, contract-check, `to_ipynb`, `format: "ipynb"`); `build.pipeline_definition(st: dict) -> dict` (scoring pipeline: Notebook activity with parameters `score_date`, `model_version`, `model_name`, `simulate_drift`; If Condition on `drift_status == "fail"` → placeholder `Fail` alert activity; default `model_version = 2`; port the shape of the old `pipeline_scoring`).
- `up.run(fc, cfg, st) -> None` steps: workspace with `description` carrying `cfg.marker`; folder `_ops`; `lh_silver` and `lh_ds` (schemas on); silver stand-in table written with `deltalake` to `abfss://<ws>@onelake.dfs.fabric.microsoft.com/<lh_silver>/Tables/silver/customers` (skip when 350,000 rows already there); same-workspace shortcut `Tables/silver/customers`; environment publish (poll with `retry_404=True`, fail on `Failed`); notebooks (default lakehouse `lh_ds`, environment attached; ops notebook into `_ops`); pipeline. All find-by-name and update in place.
- `reset.run(fc, cfg, st)`: delete the ML experiment and ML model items by name; delete the `Tables/ds/*` folders through OneLake; keep everything else.
- `down.run(fc, cfg, yes: bool)`: refuses unless `yes` and the workspace description contains `cfg.marker`.
- `__main__`: `python -m deploy {preflight,up,reset,run,verify,down,all} [--only NAME] [--force] [--yes]`.

- [ ] **Step 1: Write the failing tests:** `test_env_definition_pins_runtime_and_wheel`; `test_notebook_definition_rejects_contract_violation`; `test_pipeline_definition_has_drift_branch_and_defaults`; `test_down_refuses_unmarked_workspace`; `test_down_requires_yes`; `test_reset_only_deletes_ml_items_and_ds_tables` (fake client records calls).
- [ ] **Step 2:** Run; expect failures. **Step 3:** Implement. **Step 4:** `pytest tests -q`; expect all passed.
- [ ] **Step 5: Live:** `python -m deploy preflight` then `python -m deploy up`; expect workspace `OSFI-DS-Demo` on `fabric64nsocdn` with `lh_silver`, `lh_ds`, shortcut, `env_ds_osfi` published (state `Success`), folder `_ops`. Confirm with `Fabric-MCP-core_list-items` that only expected items exist and that `OSFI-DS-SAS-Dev` was not changed by us (no items added or removed by this deploy).
- [ ] **Step 6:** Run `python -m deploy up` again; expect no duplicate items. Commit `feat: idempotent up, reset, down`.

### Task 7: `run` and `verify` engines

**Files:** Create `deploy/{run,verify}.py`; Test `tests/test_run_verify.py`.

**Interfaces:**
- `run.notebook(fc, ws: str, nb_id: str, name: str, params: dict | None = None, timeout: int = 3600) -> dict` (job type `RunNotebook`; raises `FabricError` with notebook name, status and failure reason on `Failed`); `run.pipeline(fc, ws, pl_id, params=None, timeout=3600) -> dict`; `run.all(fc, cfg, st, only: str | None) -> list[dict]` (sequential in `cfg.notebooks` order, then the pipeline; `only` may name any notebook or `pl_ds_monthly_scoring`; records durations; refuses to start if the capacity is not Active).
- `verify.read_results(fc, ws, lh_ds) -> dict` reads `Files/verify/latest.json`; `verify.run(fc, cfg, st) -> int` first checks through the Fabric API that every item named in the Global Constraints exists in `OSFI-DS-Demo`, then runs `zz_verify_ds`, prints each check (`name`, `ok`, `detail`), writes `docs/evidence/verify-<utc>.json` including per-notebook job durations, returns 0 only if all pass.

- [ ] **Step 1: Write the failing tests:** `test_run_notebook_raises_with_failure_reason`; `test_run_all_stops_at_first_failure_and_names_it`; `test_run_all_refuses_inactive_capacity`; `test_verify_returns_nonzero_on_failed_check` (fake results).
- [ ] **Step 2-4:** Run, implement, `pytest tests -q`; expect all passed.
- [ ] **Step 5:** Commit `feat: run and verify engines`.

### Task 8: `nb_ds_00_generate_data` and the walking skeleton (live)

**Files:** Create `notebooks/nb_ds_00_generate_data.py`.

**Interfaces:** Consumes `data_gen.loan_book.generate_loan_book`, `ds_helpers.runlog`. Produces Delta `ds.loan_book` (500,000 rows) and `ds.run_log`.

- [ ] **Step 1:** Write the notebook following the cell contract (rules 1, 2, 4, 6, 7; rules 3, 5, 9 apply to 01-05 only). Cells: bootstrap (imports, seed, spark); banner; a markdown **data dictionary** table and the list of seeded quality issues that Demo 2 will find; read `silver.customers` through the shortcut and sample `customer_ids`; generate with pandas then `spark.createDataFrame`; write `ds.loan_book` overwrite; log the Delta version; checkpoint (`count == 500_000`, base rate in [0.027, 0.033]); log stages with `live=False`.
- [ ] **Step 2:** `pytest tests/test_notebook_contract.py -q`; expect passed.
- [ ] **Step 3: Live:** `python -m deploy up` (updates the notebook), then `python -m deploy run --only nb_ds_00_generate_data`; expect job `Completed`, and `ds.loan_book` readable.
- [ ] **Step 4:** Commit `feat: nb_ds_00 and walking skeleton verified live`. If anything fails, fix the root cause before moving on (this proves the deploy path for the rest).

### Task 9: `nb_ds_01_spark_ml` (Demo 1, 7 min)

**Files:** Create `notebooks/nb_ds_01_spark_ml.py`.

**Interfaces:** Consumes `ds_helpers.metrics.evaluate_binary`, `tracking.standard_tags/log_eval_plots`, `runlog.log_stage`. Produces experiment `exp_ds_credit_risk` run `lr_baseline_raw` (5 tags + `training_table`, signature, metrics `test_auc, test_pr_auc, test_ks, test_log_loss, test_calibration_gap`).

- [ ] **Step 1:** Write the notebook from brief §4 Demo 1 with these changes: **unweighted** logistic regression (calibrated by construction; markdown explains why class weights distort a PD); Live path = frame the question and target, class imbalance chart, leakage check (assert no feature derives from `default_12m` or from dates after `as_of_date`), out-of-time split and why, Spark ML pipeline, fit, evaluate, log run; Going deeper = the same baseline in scikit-learn on a 50,000-row pandas sample with a timing comparison, and a calibration discussion. Checkpoint asserts AUC in [0.70, 0.85], 5 tags, `test_calibration_gap <= 0.005`. Markdown per the contract, each output followed by "how to read this".
- [ ] **Step 2:** `pytest tests/test_notebook_contract.py -q`; expect passed.
- [ ] **Step 3: Live:** `python -m deploy up`, then `python -m deploy run --only nb_ds_01_spark_ml`; expect `Completed`; live-path seconds (sum of `live=True` rows for this notebook in `ds.run_log`) ≤ 420.
- [ ] **Step 4:** Commit `feat: nb_ds_01 verified live`.

### Task 10: `nb_ds_02_data_wrangler` (Demo 2, 6 min)

**Files:** Create `notebooks/nb_ds_02_data_wrangler.py`.

**Interfaces:** Consumes `ds_helpers.cleaning.clean_loan_book`. Produces `ds.loan_features` (Delta, overwrite; includes `income_to_balance`, `high_utilization`, `high_ltv`) and run `lr_wrangled` (`feature_set = "wrangled_v1"`).

- [ ] **Step 1:** Write from brief §4 Demo 2. Live path: profile the 50,000-row pandas sample (markdown lists what Data Wrangler's Summary panel will show), the five operations to click and an empty export cell, the fallback `clean_loan_book`, equality assert against the exported function, apply to full data, write features, retrain LR as `lr_wrangled`, before/after table (AUC delta against `lr_baseline_raw`). Going deeper: why the same function must run at scoring. Checkpoint: 0 duplicates, exactly 4 `employment_type` values, 0 missing `annual_income`, `lr_wrangled` AUC > `lr_baseline_raw` AUC, calibration gap ≤ 0.005.
- [ ] **Step 2:** Contract test; expect passed.
- [ ] **Step 3: Live:** `deploy up`, `deploy run --only nb_ds_02_data_wrangler`; expect `Completed`, live seconds ≤ 360.
- [ ] **Step 4:** Commit `feat: nb_ds_02 verified live`.

### Task 11: `nb_ds_03_mlflow_registry` (Demo 3, 8 min)

**Files:** Create `notebooks/nb_ds_03_mlflow_registry.py`.

**Interfaces:** Consumes `registry.register_once`, `model_card.build_model_card/render_model_card_md`, `drift.psi_edges`. Produces `ml_ds_credit_risk_pd` v1 (`validation_status=candidate`, `owner`, `intended_use`, `training_table`), a `model_card.md` artifact and `pd_reference_edges.json` (PD decile edges on the training sample) on the source run.

- [ ] **Step 1:** Write from brief §4 Demo 3. Deterministic rule printed: among runs named `lr_baseline_raw` or `lr_wrangled`, highest `metrics.test_auc` (latest wins ties). `register_once(..., expect_versions=0)`; assert the signature; set the 4 tags; log model card and reference edges to the source run (`MlflowClient.log_artifact`/`log_dict`); print lineage notebook → run → version. Presenter cues for the UI walk (compare runs, open the run, open the model item). Checkpoint: v1 exists with signature, 4 tags, source run has `data_version` and `git_commit`.
- [ ] **Step 2:** Contract test. **Step 3: Live:** `deploy run --only nb_ds_03_mlflow_registry` twice; expect `Completed` both times and still exactly one model version.
- [ ] **Step 4:** Commit `feat: nb_ds_03 verified live`.

### Task 12: `nb_ds_04_automl_synapseml` (Demo 4, 6 min live)

**Files:** Create `notebooks/nb_ds_04_automl_synapseml.py`.

**Interfaces:** Consumes `metrics.auc_by_group`, `promotion.promotion_decision`, `registry.register_once`, `drift.psi_edges`. Produces runs `automl_flaml_120s` (parent, nested trials, `live=False` stages), `lgbm_synapseml_full`; `ml_ds_credit_risk_pd` v2 (`challenger`); reference edges and model card on the run.

- [ ] **Step 1:** Write from brief §4 Demo 4. Changes: `mlflow.set_experiment` in cell 0 (the old notebook started runs before setting it); LightGBM without `isUnbalance` so scores stay calibrated; compute `auc_by_group` by province for v1 and v2; print `promotion_decision` result as "eligible for independent review"; **no promotion**; `register_once(..., expect_versions=1)`; side-by-side v1/v2 table; Going deeper: AUC by origination year (vintage) for both versions; parameter `run_automl=True`, `automl_time_budget=120`. Checkpoint: v2 AUC > v1 AUC, v2 tagged `challenger`, calibration gap ≤ 0.005, promotion decision eligible.
- [ ] **Step 2:** Contract test. **Step 3: Live:** `deploy run --only nb_ds_04_automl_synapseml`; expect `Completed`; only experiment `exp_ds_credit_risk` exists; live seconds (excluding pre-run) ≤ 360.
- [ ] **Step 4:** If v2 does not beat v1, return to Task 2 and fix the generator; do not touch the assertion. Commit `feat: nb_ds_04 verified live`.

### Task 13: `nb_ds_05_batch_scoring` and `pl_ds_monthly_scoring` (Demo 5, 6 min)

**Files:** Create `notebooks/nb_ds_05_batch_scoring.py`.

**Interfaces:** Consumes `drift.psi_from_edges/drift_status`, `metrics.calibration_gap`. Produces `ds.loan_scores` (`loan_id, province, product_type` plus `pd_score, risk_band, model_name, model_version, score_date, scoring_run_id`), an exit JSON `{"drift_status", "psi", "rows", "score_date"}`, and parameters `model_name="ml_ds_credit_risk_pd", model_version=2, score_date="2025-12-31", simulate_drift=False, drift_cohort_months=12`.

- [ ] **Step 1:** Write from brief §4 Demo 5. `MLFlowTransformer` with an explicit version; add lineage columns and `risk_band` A-E; write with `replaceWhere("score_date = '<date>'")` **twice** and assert equal counts; PSI of the latest `drift_cohort_months` cohort's `pd_score` against the model version's `pd_reference_edges.json` (loaded from its source run); `simulate_drift` shifts the cohort scores to demonstrate the alert; calibration check; distribution by province and band; markdown shows the Apply-this-model wizard click path and the SQL endpoint T-SQL query to run. Exit with the JSON via `notebookutils.notebook.exit`. Checkpoint: counts equal, status in {ok, warn} unless `simulate_drift`, calibration gap ≤ 0.005.
- [ ] **Step 2:** Contract test. **Step 3: Live:** `deploy run --only nb_ds_05_batch_scoring`, then `deploy run --only pl_ds_monthly_scoring` (the pipeline; Task 7's `only` accepts its name); expect both succeed and `ds.loan_scores` row count equals `ds.loan_features` row count with a single distinct `scoring_run_id` (the pipeline's run replaced the notebook's rows). Live seconds ≤ 360.
- [ ] **Step 4:** Commit `feat: nb_ds_05 and scoring pipeline verified live`.

### Task 14: The verify notebook

**Files:** Create `ops/zz_verify_ds.py`.

**Interfaces:** Writes `Files/verify/latest.json` = `{"ok": bool, "checks": [{"name", "ok", "detail"}]}` to `lh_ds`. Consumes `retry.wait_until`.

- [ ] **Step 1:** Implement checks (each a named entry): only experiment `exp_ds_credit_risk` exists; table counts and quality (500,000 `ds.loan_book`; `ds.loan_features` no duplicates, 4 employment values, no missing income); run existence and tags (`lr_baseline_raw`, `lr_wrangled`, `automl_flaml_120s`, `lgbm_synapseml_full`); AUC band and ordering (v2 > v1; `lr_wrangled` > baseline); v1 and v2 signature, tags and statuses; `ds.loan_scores` count equals features count, one `scoring_run_id` per `score_date`, lineage columns non-null; PSI status in {ok, warn}; calibration gap ≤ 0.005; live-path seconds per notebook against the budgets (reported as `ok=False` when exceeded); the SQL endpoint answers `SELECT COUNT(*) FROM ds.loan_scores` (use `spark.read.synapsesql`; wrap in `wait_until` with a 5-minute timeout).
- [ ] **Step 2:** `pytest tests/test_notebook_contract.py -q`; expect passed.
- [ ] **Step 3: Live:** `python -m deploy up` then `python -m deploy verify`; expect exit code 0 with every check printed `ok`.
- [ ] **Step 4:** Commit `feat: verify notebook and evidence`.

### Task 15: End-to-end proof, twice

**Files:** Modify `deploy/__main__.py` so `all` = preflight → up → reset → run → verify.

- [ ] **Step 1:** `python -m deploy all` on the current workspace; expect exit 0 and a new `docs/evidence/verify-*.json`.
- [ ] **Step 2:** Run `python -m deploy all` a second time; expect exit 0 and the same end state (compare item list and model version count: exactly 2 versions, 1 experiment).
- [ ] **Step 3: Clean-state proof:** `python -m deploy down --yes` (workspace `OSFI-DS-Demo` only), then `python -m deploy all` from nothing; expect exit 0. Record total time and per-notebook durations.
- [ ] **Step 4:** Commit `test: end-to-end deploy proven from clean and on re-run`, with the evidence files.

### Task 16: Documentation

**Files:** Create `README.md`, `docs/demo-guide.md`, `docs/evidence/README.md`.

- [ ] **Step 1:** README: prerequisites (az login, F64 Active), the one command, what each subcommand does, library versions observed in Fabric (read from the verify evidence), reset and replay, troubleshooting (capacity paused, job in progress, publish slow). Demo guide: one section per demo with deck topic, time budget, the live path, presenter cues, expected numbers (taken from the verified runs, not invented), the UI-only steps (Data Wrangler, Apply this model wizard, compare runs) with a click-path, and a short "differences from the deck" list (F64 not F4, stand-in `lh_silver`, placeholder alert, ◆ items proven by `verify`). State what Nicolas must still do (Git integration, Teams or Outlook connection, capacity pause).
- [ ] **Step 2:** Check every number in the guide against `docs/evidence/verify-*.json`. Commit `docs: README and demo guide`.

### Task 17: Fresh-eyes review and fixes

- [ ] **Step 1:** Dispatch one fresh reviewer on the whole repository against the spec (no live access); triage findings; fix real defects with tests.
- [ ] **Step 2:** `pytest -q` green; `python -m deploy verify` exit 0; `git status` clean. Commit `fix: review findings`.

---

## Self-review (spec coverage)

- Goals G1-G5 → Tasks 6-7, 15 (one command, idempotent); 8-13 (deck names, demos pass); 4 and each notebook task (markdown contract); every notebook banner.
- Design 6.3 commands → Tasks 5-7, 15; 6.4 storyline and 6.5 contract → Tasks 4, 9-13; 6.6 data and modelling decisions → Tasks 2, 9, 11, 12, 13; section 7 acceptance → Task 14; section 8 manual items → Task 16.
- Review Focus 1-5 each map to a named test or check (Tasks 5, 6, 4/14, 3/14).
- Type consistency: `register_once` returns `(int, bool)` in Tasks 3, 11, 12; `drift_status` values `"ok"|"warn"|"fail"` in Tasks 3 and 13 and the pipeline condition; run-log `live` and `notebook` fields in Tasks 3 and 14.
