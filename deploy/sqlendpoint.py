"""T-SQL access to a lakehouse SQL analytics endpoint, as a report author or SQL user would use it.

Uses the signed-in user's Azure CLI token (no password) through the Microsoft ODBC Driver 18 for SQL Server and pyodbc.
"""
from __future__ import annotations

import struct
import subprocess

SQL_COPT_SS_ACCESS_TOKEN = 1256  # connection attribute for an Entra access token
RESOURCE = "https://database.windows.net"


def token_struct(token: str) -> bytes:
    """The access-token layout the ODBC driver expects: 4-byte length, then the UTF-16-LE token."""
    raw = token.encode("utf-16-le")
    return struct.pack("<I", len(raw)) + raw


def sql_token() -> str:
    return subprocess.run(
        ["az", "account", "get-access-token", "--resource", RESOURCE, "--query", "accessToken", "-o", "tsv"],
        capture_output=True, text=True, check=True, shell=True,
    ).stdout.strip()


def connect(server: str, database: str, token: str):
    try:
        import pyodbc
    except ImportError as exc:
        raise RuntimeError("the SQL endpoint check needs pyodbc and the ODBC Driver 18 for SQL Server: pip install pyodbc") from exc
    return pyodbc.connect(
        f"Driver={{ODBC Driver 18 for SQL Server}};Server={server};Database={database};Encrypt=yes;TrustServerCertificate=no",
        attrs_before={SQL_COPT_SS_ACCESS_TOKEN: token_struct(token)}, timeout=60,
    )


def scalar_counter(server: str, database: str):
    """A function that runs a COUNT query on the endpoint and returns the integer. A new connection per call, so a stale one cannot stick."""
    def count(sql: str) -> int:
        with connect(server, database, sql_token()) as connection:
            return int(connection.cursor().execute(sql).fetchone()[0])

    return count
