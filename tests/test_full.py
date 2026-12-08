import pytest

from deploy import full
from deploy.client import FabricError
from deploy.config import Config


def recorder(log, results=None):
    results = results or {}

    def make(name):
        def stage(*args, **kwargs):
            log.append(name)
            return results.get(name, 0)

        return stage

    return {name: make(name) for name in ("preflight", "up", "reset", "run", "verify")}


def test_all_runs_the_stages_in_order_and_returns_the_verify_exit_code():
    log = []
    assert full.run(None, Config(), {}, stages=recorder(log)) == 0
    assert log == ["preflight", "up", "reset", "run", "verify"]


def test_all_returns_nonzero_when_verify_fails():
    assert full.run(None, Config(), {}, stages=recorder([], {"verify": 1})) == 1


def test_all_stops_at_the_first_failing_stage():
    log = []

    stages = recorder(log)

    def failing_up(*args, **kwargs):
        log.append("up")
        raise FabricError("capacity is Paused")

    stages["up"] = failing_up
    with pytest.raises(FabricError, match="Paused"):
        full.run(None, Config(), {}, stages=stages)
    assert log == ["preflight", "up"]


def test_all_passes_force_to_preflight_and_up_only():
    seen = {}

    def preflight(fc, cfg, force=False):
        seen["preflight"] = force

    def up(fc, cfg, st, steps=None):
        seen["up"] = steps

    stages = {"preflight": preflight, "up": up, "reset": lambda *a, **k: None, "run": lambda *a, **k: None, "verify": lambda *a, **k: 0}
    full.run(None, Config(), {}, force=True, stages=stages)
    assert seen == {"preflight": True, "up": None}
