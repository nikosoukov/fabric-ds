import pytest

from ds_helpers.model_card import build_model_card, render_model_card_md
from ds_helpers.promotion import promotion_decision
from ds_helpers.registry import register_once
from ds_helpers.retry import wait_until


def _registrar(existing):
    calls = []

    def register():
        calls.append("register")
        return len(existing) + 1

    return (lambda: list(existing)), register, calls


def test_register_once_creates_when_count_matches():
    lister, register, calls = _registrar([])
    assert register_once(lister, register, expect_versions=0) == (1, True)
    assert calls == ["register"]


def test_register_once_skips_when_extra_version_exists():
    lister, register, calls = _registrar([1, 2])
    assert register_once(lister, register, expect_versions=1) == (2, False)
    assert register_once(lister, register, expect_versions=0) == (1, False)
    assert calls == []


def test_register_once_raises_if_earlier_version_missing():
    lister, register, _ = _registrar([])
    with pytest.raises(RuntimeError, match="register v1 first"):
        register_once(lister, register, expect_versions=1)


def test_register_once_force_registers():
    lister, register, calls = _registrar([1])
    assert register_once(lister, register, expect_versions=0, force=True) == (2, True)
    assert calls == ["register"]


CANDIDATE = {"auc": 0.835, "calibration_gap": 0.001, "auc_by_province": {"ON": 0.83, "QC": 0.84}}


def test_promotion_eligible_when_all_conditions_hold():
    challenger = {"auc": 0.888, "calibration_gap": 0.0006, "auc_by_province": {"ON": 0.88, "QC": 0.89}}
    result = promotion_decision(CANDIDATE, challenger)
    assert result == {"eligible": True, "reasons": []}


def test_promotion_reports_each_failing_condition():
    challenger = {"auc": 0.840, "calibration_gap": 0.02, "auc_by_province": {"ON": 0.82, "QC": 0.85}}
    result = promotion_decision(CANDIDATE, challenger)
    assert result["eligible"] is False
    assert len(result["reasons"]) == 3
    joined = " ".join(result["reasons"])
    assert "AUC gain" in joined and "calibration" in joined and "ON" in joined


def test_model_card_has_required_sections():
    card = build_model_card(
        model_name="ml_ds_credit_risk_pd", version=1, intended_use="training demo, synthetic data",
        limitations=["synthetic data", "not validated for production"], training_table="ds.loan_features@v3",
        data_version=3, metrics={"auc": 0.835}, owner="ds-demo",
    )
    md = render_model_card_md(card)
    for heading in ("# Model card: ml_ds_credit_risk_pd v1", "## Intended use", "## Limitations", "## Training data", "## Performance", "## Owner"):
        assert heading in md
    assert "- synthetic data" in md and "ds.loan_features@v3" in md and "0.835" in md


def test_wait_until_retries_then_succeeds():
    states = iter([False, False, True])
    sleeps = []
    assert wait_until(lambda: next(states), timeout=60, interval=5, sleep=sleeps.append) is True
    assert sleeps == [5, 5]


def test_wait_until_times_out():
    sleeps = []
    assert wait_until(lambda: False, timeout=20, interval=5, sleep=sleeps.append) is False
    assert sleeps == [5, 5, 5, 5]
