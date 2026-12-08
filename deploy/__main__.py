"""python -m deploy <command>: preflight | up | reset | run | verify | down | all."""
from __future__ import annotations

import argparse
import os
import sys

from deploy import down, full, preflight, reset, up, verify
from deploy import run as runner
from deploy.client import Fabric, FabricError
from deploy.config import load_config
from deploy.state import load_state, refresh_state, save_state

COMMANDS = ["preflight", "up", "reset", "run", "verify", "down", "all"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m deploy", description="Build, run and verify the OSFI data-science demo workspace.")
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("steps", nargs="*", help="for `up`: limit to these steps")
    parser.add_argument("--only", help="for `run`: a single notebook or the pipeline")
    parser.add_argument("--force", action="store_true", help="continue even if jobs are running in the workspace")
    parser.add_argument("--yes", action="store_true", help="confirm destructive commands (down)")
    args = parser.parse_args(argv)

    fc = Fabric(log=print)
    cfg = load_config(env=os.environ)
    st = load_state()
    try:
        if args.command == "preflight":
            result = preflight.run(fc, cfg, force=args.force)
            cap = result["capacity"]
            print(f"user {result['user']} | tenant {result['tenant']}")
            print(f"capacity {cap['displayName']} {cap['sku']} {cap['region']} {cap['state']}")
            print(f"workspace {cfg.workspace}: {result['workspace_id'] or 'not created yet'}")
        elif args.command == "up":
            preflight.run(fc, cfg, force=args.force)
            up.run(fc, cfg, st, args.steps or None)
        elif args.command == "reset":
            reset.run(fc, cfg, refresh_state(fc, cfg, st))
        elif args.command == "run":
            preflight.run(fc, cfg, force=args.force)
            runner.all(fc, cfg, refresh_state(fc, cfg, st), only=args.only)
        elif args.command == "verify":
            return verify.run(fc, cfg, refresh_state(fc, cfg, st))
        elif args.command == "all":
            return full.run(fc, cfg, st, force=args.force)
        elif args.command == "down":
            down.run(fc, cfg, yes=args.yes)
            if args.yes:
                save_state({})
    except FabricError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
