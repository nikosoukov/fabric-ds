import os

os.environ.setdefault("MPLBACKEND", "Agg")  # headless plotting; Tk is unreliable in the venv

import pytest

from data_gen.loan_book import generate_loan_book
from tests.support import fit_eval, raw_features, wrangled_features


@pytest.fixture(scope="session")
def book():
    return generate_loan_book()


@pytest.fixture(scope="session")
def fits(book):
    """One fit per model and feature set, shared by every test that needs a score."""
    raw = raw_features(book)
    wrangled = wrangled_features(book)
    return {
        "lr_raw": fit_eval("lr", raw),
        "lr_wrangled": fit_eval("lr", wrangled),
        "lgbm_wrangled": fit_eval("lgbm", wrangled),
    }
