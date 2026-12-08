# Evidence

Each `python -m deploy verify` (and each `python -m deploy all`) writes one file here: `verify-<UTC timestamp>.json`.

| Field | Meaning |
|---|---|
| `utc` | When the check ran |
| `workspace`, `capacity` | What was checked (`OSFI-DS-Demo` on your capacity) |
| `ok` | `true` only if **every** check passed |
| `checks` | One entry per named acceptance check: `name`, `ok`, `detail` (the measured values) |
| `durations` | Seconds per notebook run (the live paths of Demos 1 to 5 against their time budgets) |

The numbers in [`../demo-guide.md`](../demo-guide.md) are copied from the latest passing file. The data and seeds are fixed, so the metrics repeat exactly; only the durations vary.

To read the latest result:

```powershell
python -m deploy verify
```

A failing check is never loosened to pass: the thresholds (baseline AUC 0.70 to 0.85, LightGBM at least 0.02 above the logistic regression, PSI warn at 0.10 and fail at 0.25) are fixed in the design.
