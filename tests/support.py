"""Test-only model utilities: feature sets and scikit-learn models that mirror what the demo notebooks do."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data_gen.loan_book import SEED, TRAIN_CUTOFF

NUMERIC_RAW = [
    "annual_income", "balance", "credit_limit", "utilization", "interest_rate",
    "credit_score", "dti", "ltv", "delinquencies_12m", "months_on_book",
]
CATEGORICAL = ["province", "product_type", "employment_type", "rate_type"]
ENGINEERED = ["income_to_balance", "high_utilization", "high_ltv"]


def _is_train(df: pd.DataFrame) -> np.ndarray:
    return (pd.to_datetime(df["origination_date"]) < pd.Timestamp(TRAIN_CUTOFF)).to_numpy()


def raw_features(df: pd.DataFrame):
    """The raw columns as they arrive: dirty employment values, missing income, duplicates kept."""
    X = df[NUMERIC_RAW + CATEGORICAL].copy()
    X[CATEGORICAL] = X[CATEGORICAL].fillna("none")
    return X, df["default_12m"].to_numpy(), _is_train(df), df["origination_date"].to_numpy()


def wrangled_features(df: pd.DataFrame):
    """The Data Wrangler steps plus three engineered features."""
    d = df.drop_duplicates().copy()
    d["employment_type"] = (
        d["employment_type"].str.strip().str.lower().str.replace("self-employed", "self_employed", regex=False)
    )
    d["annual_income"] = d["annual_income"].fillna(d["annual_income"].median())
    d["income_to_balance"] = d["annual_income"] / (d["balance"].abs() + 1.0)
    d["high_utilization"] = (d["utilization"].fillna(0.0) > 0.9).astype(int)
    d["high_ltv"] = (d["ltv"].fillna(0.0) > 0.85).astype(int)
    X = d[NUMERIC_RAW + ENGINEERED + CATEGORICAL].copy()
    X[CATEGORICAL] = X[CATEGORICAL].fillna("none")
    return X, d["default_12m"].to_numpy(), _is_train(d), d["origination_date"].to_numpy()


def _model(estimator, columns, scale: bool):
    categorical = [c for c in columns if c in CATEGORICAL]
    numeric = [c for c in columns if c not in CATEGORICAL]
    num_steps = [SimpleImputer(strategy="median")] + ([StandardScaler()] if scale else [])
    pre = ColumnTransformer([
        ("num", make_pipeline(*num_steps), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    return make_pipeline(pre, estimator)


def fit_eval(kind: str, features) -> SimpleNamespace:
    """Fit on the pre-2024 rows, score everything. kind is 'lr' or 'lgbm'."""
    X, y, is_train, dates = features
    if kind == "lr":
        model = _model(LogisticRegression(max_iter=500), X.columns, scale=True)
    else:
        from lightgbm import LGBMClassifier

        model = _model(
            LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, random_state=SEED, verbose=-1),
            X.columns, scale=False,
        )
    model.fit(X[is_train], y[is_train])
    p_train = model.predict_proba(X[is_train])[:, 1]
    p_test = model.predict_proba(X[~is_train])[:, 1]
    return SimpleNamespace(
        p_train=p_train, p_test=p_test, y_test=y[~is_train], dates_test=pd.to_datetime(pd.Series(dates[~is_train])).to_numpy(),
        auc=float(roc_auc_score(y[~is_train], p_test)),
    )


def fit_code_lgbm(features) -> SimpleNamespace:
    """LightGBM on the registered model's inputs: numeric features plus fixed integer category codes."""
    from lightgbm import LGBMClassifier

    from ds_helpers.features import CATEGORIES, CODE_COLUMNS, NUMERIC_FEATURES, category_code

    X, y, is_train, _ = features
    coded = X[NUMERIC_FEATURES].copy()
    for name, categories in CATEGORIES.items():
        coded[f"{name}_code"] = X[name].map(lambda v, c=categories: category_code(v, c))
    model = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, random_state=SEED, verbose=-1)
    model.fit(coded[is_train], y[is_train], categorical_feature=CODE_COLUMNS)
    p_test = model.predict_proba(coded[~is_train])[:, 1]
    return SimpleNamespace(
        auc=float(roc_auc_score(y[~is_train], p_test)), gap=float(abs(p_test.mean() - y[~is_train].mean())),
    )


def psi(expected, actual, bins: int = 10) -> float:
    """Population stability index with quantile bins from the reference (independent of ds_helpers)."""
    exp_arr, act_arr = np.asarray(expected, float), np.asarray(actual, float)
    edges = np.unique(np.quantile(exp_arr, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.clip(np.histogram(exp_arr, bins=edges)[0] / len(exp_arr), 1e-6, None)
    a = np.clip(np.histogram(act_arr, bins=edges)[0] / len(act_arr), 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))
