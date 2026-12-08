"""The one command: preflight, up, reset, run, verify. Stops at the first stage that raises; returns the verify exit code."""
from __future__ import annotations

from typing import Callable

from deploy import preflight, reset, up, verify
from deploy import run as runner
from deploy.client import Fabric
from deploy.config import Config
from deploy.state import refresh_state, save_state


def _default_stages() -> dict[str, Callable]:
    return {
        "preflight": preflight.run,
        "up": up.run,
        "reset": reset.run,
        "run": runner.all,
        "verify": verify.run,
    }


def run(fc: Fabric, cfg: Config, st: dict, force: bool = False, stages: dict[str, Callable] | None = None) -> int:
    s = stages or _default_stages()
    print("== preflight", flush=True)
    s["preflight"](fc, cfg, force=force)
    print("== up", flush=True)
    s["up"](fc, cfg, st, None)
    if stages is None:  # the real stages need the IDs that `up` just created
        st = refresh_state(fc, cfg, st)
        save_state(st)
    print("== reset (every run starts from zero)", flush=True)
    s["reset"](fc, cfg, st)
    print("== run", flush=True)
    s["run"](fc, cfg, st)
    print("== verify", flush=True)
    return int(s["verify"](fc, cfg, st))
