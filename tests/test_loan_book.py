import numpy as np
import pandas as pd

from data_gen.loan_book import generate_loan_book, generate_silver_customers
from tests.support import fit_code_lgbm, psi, wrangled_features

COLUMNS = [
    "loan_id", "customer_id", "province", "product_type", "origination_date", "as_of_date", "months_on_book",
    "balance", "credit_limit", "utilization", "interest_rate", "rate_type", "credit_score", "annual_income",
    "dti", "ltv", "delinquencies_12m", "employment_type", "default_12m",
]
CLEAN_EMPLOYMENT = {"salaried", "self_employed", "retired", "other"}


def test_schema_and_rows(book):
    assert len(book) == 500_000
    assert list(book.columns) == COLUMNS


def test_seeded_issues(book):
    assert len(book) - len(book.drop_duplicates()) == 2_500
    assert abs(book["annual_income"].isna().mean() - 0.02) <= 0.003
    assert abs((~book["employment_type"].isin(CLEAN_EMPLOYMENT)).mean() - 0.03) <= 0.004
    assert abs((book["balance"] < 0).mean() - 0.001) <= 0.0003


def test_base_rate(book):
    assert 0.027 <= book["default_12m"].mean() <= 0.033


def test_lr_baseline_auc_band(fits):
    assert 0.70 <= fits["lr_raw"].auc <= 0.85, fits["lr_raw"].auc


def test_wrangled_features_add_lift(fits):
    assert fits["lr_wrangled"].auc >= fits["lr_raw"].auc + 0.005


def test_lightgbm_beats_lr(fits):
    assert fits["lgbm_wrangled"].auc >= fits["lr_wrangled"].auc + 0.02


def test_scores_are_calibrated_out_of_time(fits):
    for name in ("lr_wrangled", "lgbm_wrangled"):
        gap = abs(fits[name].p_test.mean() - fits[name].y_test.mean())
        assert gap <= 0.005, (name, gap)


def test_lightgbm_on_integer_codes_keeps_its_edge_and_calibration(book, fits):
    coded = fit_code_lgbm(wrangled_features(book))
    assert coded.auc >= fits["lr_wrangled"].auc + 0.02, coded.auc
    assert coded.gap <= 0.005, coded.gap


def test_latest_cohort_drift_in_band(fits):
    f = fits["lr_wrangled"]
    cohort = f.dates_test >= np.datetime64("2024-07-01")
    value = psi(f.p_train, f.p_test[cohort])
    assert 0.05 <= value < 0.25, value


def test_deterministic():
    a = generate_loan_book(n=20_000)
    b = generate_loan_book(n=20_000)
    pd.testing.assert_frame_equal(a, b)


def test_silver_customers_shape():
    c = generate_silver_customers(n=1_000)
    assert list(c.columns) == ["customer_id", "customer_since", "segment"]
    assert c["customer_id"].is_unique and len(c) == 1_000
