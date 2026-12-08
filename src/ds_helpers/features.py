"""The model's input contract: 13 numeric features plus 4 fixed integer codes for the categorical columns.

LightGBM scores the codes directly, so the registered model needs no Spark preprocessing and PREDICT can run it on
`ds.loan_features` as it is. A code of -1.0 means "missing or unseen" and LightGBM treats it as missing.
"""
from __future__ import annotations

NUMERIC_FEATURES = [
    "annual_income", "balance", "credit_limit", "utilization", "interest_rate",
    "credit_score", "dti", "ltv", "delinquencies_12m", "months_on_book",
    "income_to_balance", "high_utilization", "high_ltv",
]
CATEGORIES = {
    "province": ["ON", "QC", "BC", "AB", "MB", "SK", "NS", "NB", "NL", "PE", "YT", "NT", "NU"],
    "product_type": ["mortgage", "heloc", "auto", "card", "personal"],
    "employment_type": ["salaried", "self_employed", "retired", "other"],
    "rate_type": ["fixed", "variable"],
}
CODE_COLUMNS = [f"{name}_code" for name in CATEGORIES]
MODEL_INPUT_COLS = NUMERIC_FEATURES + CODE_COLUMNS


def category_code(value, categories: list[str]) -> float:
    """Fixed integer code of `value` in `categories`; -1.0 when it is missing or not in the list."""
    return float(categories.index(value)) if value in categories else -1.0


def case_expression(column: str, categories: list[str]) -> str:
    """Spark SQL CASE expression that computes the same code as `category_code` (use with F.expr)."""
    branches = " ".join(f"WHEN {column} = '{value}' THEN {float(i)}" for i, value in enumerate(categories))
    return f"CASE {branches} ELSE -1.0 END"
