import struct

import pytest

from deploy import sqlendpoint
from deploy.verify import check_sql_endpoint


def test_token_struct_is_length_prefixed_utf16le():
    assert sqlendpoint.token_struct("ab") == struct.pack("<I", 4) + b"a\x00b\x00"


def test_check_passes_once_the_endpoint_has_synced():
    answers = iter([0, 0, 497_500])  # the first polls see an empty table: metadata not synced yet
    queries = []

    def count(sql):
        queries.append(sql)
        return next(answers)

    sleeps = []
    result = check_sql_endpoint(lambda sql: 497_500 if "loan_features" in sql else count(sql), sleep=sleeps.append, timeout=300, interval=20)
    assert result["ok"] is True and result["name"] == "sql_analytics_endpoint_serves_scores"
    assert "497,500" in result["detail"] and sleeps == [20, 20]
    assert any("ds.loan_scores" in q for q in queries)


def test_check_fails_with_the_last_error_when_the_endpoint_never_answers():
    def broken(sql):
        raise RuntimeError("login timeout")

    result = check_sql_endpoint(broken, sleep=lambda s: None, timeout=60, interval=20)
    assert result["ok"] is False and "login timeout" in result["detail"]


def test_check_fails_when_counts_disagree_with_the_feature_table():
    result = check_sql_endpoint(lambda sql: 10 if "loan_scores" in sql else 497_500, sleep=lambda s: None, timeout=40, interval=20)
    assert result["ok"] is False and "10" in result["detail"] and "497,500" in result["detail"]


def test_connect_without_pyodbc_explains_how_to_install(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "pyodbc":
            raise ImportError("no pyodbc")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(RuntimeError, match="pip install pyodbc"):
        sqlendpoint.connect("server", "db", "token")
