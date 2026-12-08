"""Idempotent model registration: re-running a notebook must not silently create extra versions."""
from __future__ import annotations

from typing import Callable


def register_once(
    list_versions: Callable[[], list[int]],
    register: Callable[[], int],
    expect_versions: int,
    force: bool = False,
) -> tuple[int, bool]:
    """Register a new model version only when the model has exactly `expect_versions` versions.

    Returns (version, created). With more versions than expected the existing version number
    `expect_versions + 1` is returned and nothing is registered; with fewer, registration is out of order.
    """
    count = len(list_versions())
    if force:
        return register(), True
    if count < expect_versions:
        raise RuntimeError(f"model has {count} versions; register v{count + 1} first")
    if count == expect_versions:
        return register(), True
    return expect_versions + 1, False
