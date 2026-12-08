"""Polling helper for conditions that settle with a delay, such as the SQL analytics endpoint sync."""
from __future__ import annotations

import time
from typing import Callable


def wait_until(fn: Callable[[], bool], timeout: float, interval: float, sleep: Callable[[float], None] = time.sleep) -> bool:
    """Call `fn` until it returns True or `timeout` seconds of waiting have been spent. Returns the final outcome."""
    attempts = int(timeout // interval)
    for attempt in range(attempts + 1):
        if fn():
            return True
        if attempt < attempts:
            sleep(interval)
    return False
