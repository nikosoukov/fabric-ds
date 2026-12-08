"""Synthetic Canadian retail loan book for the Fabric for Data Scientists demos.

SYNTHETIC DATA · for training only · no OSFI or OCA data.

Every value is drawn from invented distributions with a fixed seed. The default process mixes
linear effects with a few non-linear ones (a credit-score hinge, risk interactions, thresholds), so a
gradient-boosted model legitimately outperforms logistic regression. Credit scores and utilisation drift
gradually for loans originated after 2021, which gives the monitoring demo something real to detect.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

SEED = 20261022
DEFAULT_ROWS = 500_000
CUSTOMER_POOL = 660_000  # about 350,000 distinct customers from 500,000 loans
ORIGINATION_START = date(2018, 1, 1)
ORIGINATION_END = date(2025, 6, 30)
AS_OF_DATE = date(2025, 12, 31)
TRAIN_CUTOFF = date(2024, 1, 1)
DRIFT_START = date(2022, 1, 1)

PROVINCE_WEIGHTS = {
    "ON": 0.385, "QC": 0.222, "BC": 0.137, "AB": 0.118, "MB": 0.036, "SK": 0.030, "NS": 0.027,
    "NB": 0.021, "NL": 0.014, "PE": 0.004, "YT": 0.002, "NT": 0.002, "NU": 0.002,
}
PRODUCT_WEIGHTS = {"mortgage": 0.30, "heloc": 0.12, "auto": 0.18, "card": 0.28, "personal": 0.12}
EMPLOYMENT_WEIGHTS = {"salaried": 0.62, "self_employed": 0.14, "retired": 0.14, "other": 0.10}

# Revolving products (card, heloc) draw a credit limit and a utilisation ratio.
PRODUCTS = {
    "mortgage": {"balance_median": 320_000, "balance_sigma": 0.45, "rate": (3.0, 7.0), "rate_type": True, "ltv": True, "product_effect": -0.4},
    "heloc": {"revolving": True, "limit_median": 120_000, "limit_sigma": 0.40, "u_alpha": 2.2, "u_beta": 2.0, "rate": (5.0, 9.0), "rate_type": True, "ltv": True, "product_effect": -0.2},
    "auto": {"balance_median": 28_000, "balance_sigma": 0.50, "rate": (5.0, 11.0), "rate_type": False, "ltv": False, "product_effect": 0.0},
    "card": {"revolving": True, "limit_median": 9_000, "limit_sigma": 0.50, "u_alpha": 2.2, "u_beta": 2.0, "rate": (19.99, 22.99), "rate_type": False, "ltv": False, "product_effect": 0.5},
    "personal": {"balance_median": 15_000, "balance_sigma": 0.60, "rate": (7.0, 14.0), "rate_type": True, "ltv": False, "product_effect": 0.3},
}

TARGET_BASE_RATE = 0.03
DIRTY_EMPLOYMENT_RATE = 0.03
DUPLICATE_RATE = 0.005
NEGATIVE_BALANCE_RATE = 0.001
MISSING_INCOME_RATE = 0.02

# Default process. The first block is linear; the second block is what logistic regression cannot capture.
NOISE_SD = 2.0
Z_DTI_COEF = 0.4
Z_CREDIT_COEF = 0.4
DELINQUENCY_COEF = 0.3
UTIL_FLAG_COEF = 2.2         # the engineered high_utilization flag recovers this step; raw utilisation cannot
LTV_FLAG_COEF = 1.4
SELF_EMPLOYED_COEF = 0.3
HINGE_COEF = 0.008           # per credit-score point below 620
HINGE_POINT = 620
INTERACTION_COEF = 1.6       # (dti z-score) x (-credit z-score)
VARIABLE_LTV_COEF = 1.5      # high LTV on a variable-rate loan
DELINQ_UTIL_COEF = 2.0       # two or more delinquencies on a heavily used revolving line
LOW_INCOME_COEF = 1.0
LOW_INCOME_LIMIT = 30_000

# Vintage drift for loans originated after DRIFT_START.
CREDIT_DRIFT_PER_YEAR = 8.0
UTIL_DRIFT_PER_YEAR = 0.03


def _normalise(weights: dict) -> tuple[list[str], np.ndarray]:
    keys = list(weights)
    probs = np.asarray([weights[k] for k in keys], dtype=float)
    return keys, probs / probs.sum()


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _calibrate_intercept(linear: np.ndarray, target: float) -> float:
    """Bisection on the intercept so the mean predicted probability equals `target`."""
    lo, hi = -20.0, 20.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if _sigmoid(linear + mid).mean() > target:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def generate_loan_book(
    n: int = DEFAULT_ROWS,
    seed: int = SEED,
    customer_ids: np.ndarray | None = None,
) -> pd.DataFrame:
    """Build the synthetic loan book (the 19 columns of the build brief, section 2.1).

    `customer_ids` optionally supplies real-looking IDs to sample from (for example the stand-in
    silver.customers table), so a join works. Without it, IDs are generated as C + 8 digits.
    """
    rng = np.random.default_rng(seed)

    province_keys, province_p = _normalise(PROVINCE_WEIGHTS)
    product_keys, product_p = _normalise(PRODUCT_WEIGHTS)
    province = rng.choice(province_keys, size=n, p=province_p)
    product = rng.choice(product_keys, size=n, p=product_p)

    span_days = (ORIGINATION_END - ORIGINATION_START).days
    origination = pd.Timestamp(ORIGINATION_START) + pd.to_timedelta(rng.integers(0, span_days + 1, n), unit="D")
    years_drifting = np.maximum((origination - pd.Timestamp(DRIFT_START)).days.to_numpy() / 365.25, 0.0)
    months_on_book = ((AS_OF_DATE.year - origination.year) * 12 + (AS_OF_DATE.month - origination.month)).to_numpy().astype(int)

    balance = np.zeros(n)
    credit_limit = np.full(n, np.nan)
    interest_rate = np.zeros(n)
    rate_type = np.full(n, None, dtype=object)
    ltv = np.full(n, np.nan)
    product_effect = np.zeros(n)
    for name, spec in PRODUCTS.items():
        m = product == name
        k = int(m.sum())
        if spec.get("revolving"):
            limit = rng.lognormal(np.log(spec["limit_median"]), spec["limit_sigma"], k)
            u = np.clip(rng.beta(spec["u_alpha"], spec["u_beta"], k) + UTIL_DRIFT_PER_YEAR * years_drifting[m], 0.0, 1.0)
            balance[m] = limit * u
            credit_limit[m] = np.round(limit, 2)
        else:
            balance[m] = rng.lognormal(np.log(spec["balance_median"]), spec["balance_sigma"], k)
        interest_rate[m] = np.round(rng.uniform(*spec["rate"], k), 2)
        if spec["rate_type"]:
            rate_type[m] = rng.choice(["fixed", "variable"], size=k, p=[0.6, 0.4])
        if spec["ltv"]:
            ltv[m] = np.round(rng.uniform(0.20, 0.95, k), 4)
        product_effect[m] = spec["product_effect"]
    balance = np.round(balance, 2)

    negative_idx = rng.choice(n, size=int(round(NEGATIVE_BALANCE_RATE * n)), replace=False)
    balance[negative_idx] = -balance[negative_idx]

    no_limit = np.isnan(credit_limit)
    utilization = np.where(no_limit, np.nan, np.clip(balance / np.where(no_limit, 1.0, credit_limit), 0.0, 1.2))
    utilization = np.round(utilization, 4)

    credit_score = np.clip(np.round(rng.normal(720 - CREDIT_DRIFT_PER_YEAR * years_drifting, 70)), 300, 900).astype(int)
    z_credit = (credit_score - 720) / 70.0

    income_true = np.round(rng.lognormal(np.log(78_000), 0.55, n), 2)
    annual_income = income_true.copy()
    annual_income[rng.random(n) < MISSING_INCOME_RATE] = np.nan

    dti = np.round(rng.uniform(0.05, 0.65, n), 4)
    z_dti = (dti - 0.35) / 0.173
    delinquencies = rng.poisson(np.maximum(0.35 * np.exp(-0.25 * z_credit), 0.02)).astype(int)

    employment_base = rng.choice(list(EMPLOYMENT_WEIGHTS), size=n, p=_normalise(EMPLOYMENT_WEIGHTS)[1])
    employment = employment_base.astype(object)
    dirty = rng.random(n) < DIRTY_EMPLOYMENT_RATE
    salaried_variant = np.where(rng.random(n) < 0.5, "Salaried ", "SALARIED")
    employment = np.where(dirty & (employment_base == "salaried"), salaried_variant, employment)
    employment = np.where(dirty & (employment_base == "self_employed"), "Self-Employed", employment)
    employment = np.where(dirty & (employment_base == "retired"), "Retired ", employment)
    employment = np.where(dirty & (employment_base == "other"), "OTHER", employment)

    util_flag = np.nan_to_num(utilization, nan=0.0) > 0.9
    ltv_flag = np.nan_to_num(ltv, nan=0.0) > 0.85
    variable = rate_type == "variable"
    noise = rng.normal(0.0, NOISE_SD, n)
    linear = (
        Z_DTI_COEF * z_dti
        - Z_CREDIT_COEF * z_credit
        + DELINQUENCY_COEF * delinquencies
        + UTIL_FLAG_COEF * util_flag
        + LTV_FLAG_COEF * ltv_flag
        + SELF_EMPLOYED_COEF * (employment_base == "self_employed")
        + product_effect
        + HINGE_COEF * np.maximum(HINGE_POINT - credit_score, 0)
        + INTERACTION_COEF * z_dti * (-z_credit)
        + VARIABLE_LTV_COEF * (ltv_flag & variable)
        + DELINQ_UTIL_COEF * ((delinquencies >= 2) & util_flag)
        + LOW_INCOME_COEF * (income_true < LOW_INCOME_LIMIT)
        + noise
    )
    intercept = _calibrate_intercept(linear, TARGET_BASE_RATE)
    default_12m = (rng.random(n) < _sigmoid(linear + intercept)).astype(int)

    if customer_ids is None:
        customer = [f"C{value:08d}" for value in rng.integers(0, CUSTOMER_POOL, n)]
    else:
        customer = np.asarray(customer_ids)[rng.integers(0, len(customer_ids), n)]

    frame = pd.DataFrame(
        {
            "loan_id": [f"L{i:09d}" for i in range(1, n + 1)],
            "customer_id": customer,
            "province": province,
            "product_type": product,
            "origination_date": origination.date,
            "as_of_date": [AS_OF_DATE] * n,
            "months_on_book": months_on_book,
            "balance": balance,
            "credit_limit": credit_limit,
            "utilization": utilization,
            "interest_rate": interest_rate,
            "rate_type": rate_type,
            "credit_score": credit_score,
            "annual_income": annual_income,
            "dti": dti,
            "ltv": ltv,
            "delinquencies_12m": delinquencies,
            "employment_type": employment,
            "default_12m": default_12m,
        }
    )

    # Seeded duplicates: copy k rows over other rows. The row count stays n; drop_duplicates removes k rows.
    k = int(round(DUPLICATE_RATE * n))
    destinations = rng.choice(n, size=k, replace=False)
    sources = rng.choice(np.setdiff1d(np.arange(n), destinations), size=k, replace=False)
    order = np.arange(n)
    order[destinations] = sources
    return frame.iloc[order].reset_index(drop=True)


def generate_silver_customers(n: int = 350_000, seed: int = SEED) -> pd.DataFrame:
    """Stand-in for Tuesday's silver.customers: unique customer IDs with a start date and a segment."""
    rng = np.random.default_rng(seed)
    since = pd.Timestamp("2005-01-01") + pd.to_timedelta(rng.integers(0, 365 * 20, n), unit="D")
    return pd.DataFrame(
        {
            "customer_id": [f"C{i:08d}" for i in range(n)],
            "customer_since": since.date,
            "segment": rng.choice(["retail", "affluent", "small_business", "student"], n, p=[0.62, 0.18, 0.12, 0.08]),
        }
    )
